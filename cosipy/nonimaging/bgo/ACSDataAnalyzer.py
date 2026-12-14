"""
Source and background counts of a transient seen by the six ACS (BGO) panels.

Pipeline of ``ACSDataAnalyzer.extract_source_data_from_fits``:

1. Read the FITS file: one light curve per panel, and their sum.
2. Bayesian Blocks on the summed light curve: signal window and T90.
3. Polynomial background on every panel, fitted outside the signal window.
4. Choose the bins on the summed light curve (``bin_method``):
     t90            every bin inside the T90
     snr_threshold  bins inside the signal window with SNR > ``snr_threshold``
     greedy         signal-window bins added by decreasing SNR while the
                    cumulative SNR does not decrease
5. On every panel, sum observed (S+B) and background (B) counts of those bins.

With ``debug=True`` every step prints a short summary and draws one figure.

Likelihood (``ACSDataAnalyzer(likelihood=...)``):
     poisson   (default) Bayesian Blocks of bc-tools, Poisson background fit,
               SNR = (d - b) / sqrt(b), Li & Ma significance.
     gaussian  for a background with Gaussian noise. The noise sigma of every
               bin is estimated from the data (``sigma_method``), then:
               Bayesian Blocks of gdt-core with ``likelihood='gaussian'``,
               background fitted with ``PolynomialGaussian`` (weights 1/sigma^2),
               SNR and significance = (d - b) / sqrt(sum of sigma^2).
               Requires the gdt-core version with the Gaussian mode.
"""

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from bctools.analysis import BayesianBlocksLightcurve
from gdt.core.background.binned import Polynomial
from gdt.core.data_primitives import TimeBins

from cosipy.nonimaging.bgo.panels import PANEL_NAMES, panel_name

# Column of the FITS COUNT array for each panel.
_PANEL_INDEX = {p: i for i, p in enumerate(PANEL_NAMES)}

# TT seconds of 2025-01-01 00:00:00.184 UTC. ACS TIME is seconds since then.
_ACS_TIME_UNIX_EPOCH = 1735689600.184

BIN_METHODS = ("t90", "snr_threshold", "greedy")
LIKELIHOODS = ("poisson", "gaussian")

# Style of the debug figures.
_LC_STYLE = {"color": "blue", "lw": 2}
_BKG_STYLE = {"color": "red", "lw": 2}
_FONT_SIZE = 15


def counts_snr(d, b):
    """(d - b) / sqrt(b) for observed counts d and background b. Zero where b <= 0."""
    d = np.asarray(d, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, (d - b) / np.sqrt(b), 0.0)


def _snr_var(d, b, var):
    """(d - b) / sqrt(var), with var the background-only variance. Zero where var <= 0."""
    d = np.asarray(d, dtype=float)
    b = np.asarray(b, dtype=float)
    var = np.asarray(var, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(var > 0, (d - b) / np.sqrt(var), 0.0)


def _bins_overlapping(lc, window):
    """Bins whose interval overlaps [tstart, tstop]."""
    return (lc.hi_edges > window[0]) & (lc.lo_edges < window[1])


def _select_greedy(d, b, in_window, var=None):
    """Add window bins by decreasing SNR, stop when the cumulative SNR drops.

    A positive-SNR bin can still lower the cumulative SNR, because the
    background it adds grows the denominator. If no bin is kept, the
    brightest bin of the window is used. ``var`` is the background variance
    of each bin (default: ``b``, Poisson).
    """
    if var is None:
        var = b
    snr = _snr_var(d, b, var)
    order = np.flatnonzero(in_window)
    order = order[np.argsort(-snr[order])]
    order = order[snr[order] > 0]

    selected = []
    d_sum = b_sum = var_sum = 0.0
    snr_sum = -np.inf
    for i in order:
        snr_new = _snr_var(d_sum + d[i], b_sum + b[i], var_sum + var[i])
        if snr_new < snr_sum:
            break
        selected.append(i)
        d_sum += d[i]
        b_sum += b[i]
        var_sum += var[i]
        snr_sum = snr_new

    if not selected and np.any(in_window):
        window = np.flatnonzero(in_window)
        selected = [window[np.argmax(d[window])]]
    return np.sort(np.asarray(selected, dtype=int))


def _li_ma_significance(lc, t90_window):
    """Li & Ma significance of the T90 against the rest of the light curve."""
    tstart, tstop = t90_window
    on = lc.slice(tstart, tstop)
    off = [lc.slice(lc.centroids[0], tstart), lc.slice(tstop, lc.centroids[-1])]
    t_on = np.sum(on.exposure)
    t_off = sum(np.sum(x.exposure) for x in off)
    n_on = np.sum(on.rates * on.exposure)
    n_off = sum(np.sum(x.rates * x.exposure) for x in off)
    if t_off <= 0 or n_on <= 0 or n_off <= 0:
        return 0.0
    alpha = t_on / t_off
    n_tot = n_on + n_off
    return np.sqrt(2) * (
        n_on * np.log((1 + alpha) / alpha * n_on / n_tot)
        + n_off * np.log((1 + alpha) * n_off / n_tot)
    ) ** 0.5


class ACSDataAnalyzer:
    """Run the pipeline described in the module docstring.

    Args:
        likelihood: "poisson" (default, original behaviour) or "gaussian".
        sigma_method: Gaussian only. How the noise sigma of each bin is
            estimated by ``gdt.core.temporal.estimate_gaussian_uncertainty``:
            "mad" (whole light curve, robust) or "window" (background-only
            window given by ``sigma_time_range``).
        sigma_time_range: Gaussian only, with sigma_method="window":
            (tstart, tstop) in seconds from the start of the light curve,
            e.g. (0, 28) for the first 28 s. The same window is then valid
            for every FITS file, whatever its absolute TIME.
        bb_kwargs: Gaussian only. Extra arguments of gdt-core
            ``compute_bayesian_blocks``, e.g. ``{"min_significance": 3}``,
            ``{"refit_sigma": True}``, ``{"truncated": "end"}``.
    """

    def __init__(self, likelihood="poisson", sigma_method="mad",
                 sigma_time_range=None, bb_kwargs=None):
        if likelihood not in LIKELIHOODS:
            raise ValueError(f"likelihood must be one of: {', '.join(LIKELIHOODS)}")
        if likelihood == "poisson" and bb_kwargs:
            raise ValueError("bb_kwargs is only supported with likelihood='gaussian'")
        self.likelihood = likelihood
        self.sigma_method = sigma_method
        self.sigma_time_range = sigma_time_range
        self.bb_kwargs = dict(bb_kwargs or {})

    def _estimate_sigma(self, lc):
        """Gaussian noise sigma (counts) of every bin of a light curve."""
        from gdt.core.temporal import estimate_gaussian_uncertainty
        time_range = None
        if self.sigma_time_range is not None:
            # Relative to the start of the light curve -> absolute TIME
            t_start = lc.lo_edges[0]
            time_range = (t_start + self.sigma_time_range[0],
                          t_start + self.sigma_time_range[1])
        return estimate_gaussian_uncertainty(
            lc, method=self.sigma_method, time_range=time_range,
        )

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------

    def extract_source_data_from_fits(
        self,
        fits_path,
        bin_method="t90",
        snr_threshold=3.5,
        panels=PANEL_NAMES,
        p0=0.05,
        bkg_buffer=1.0,
        bkg_order=2,
        debug=False,
        plot_change_points=True,
        start_time=None,
        trigger_time=None,
    ):
        """Run the whole pipeline on one FITS file.

        Returns ``s_counts, b_counts, t90_start_unix, results``, with the
        counts as dicts panel -> value for the selected ``panels``, ready to
        be passed to the localizers. Returns ``-1, -1, -1, -1`` when the
        Bayesian Blocks or a background fit fail.

        ``plot_change_points``: with ``debug=True``, draw a line at every
        Bayesian-block change point in the Bayesian Blocks figure. False keeps
        the blocks and drops the lines.

        ``start_time``: with ``debug=True``, Unix time (s) used as T0 of the
        plots, which are then centered on it. If None, T0 is the T90 center
        (light-curve center for the per-panel figures).

        ``trigger_time``: with ``debug=True``, Unix time (s) drawn as a green
        dashed vertical line in every time plot. None draws nothing.
        """
        light_curves = self.read_fits(fits_path, panels)
        t0 = None if start_time is None else float(start_time) - _ACS_TIME_UNIX_EPOCH
        trigger = None if trigger_time is None else float(trigger_time) - _ACS_TIME_UNIX_EPOCH
        results = self.analyze(
            light_curves, bin_method, snr_threshold, p0,
            bkg_buffer, bkg_order, debug, plot_change_points, t0, trigger,
        )
        if results is None:
            return -1, -1, -1, -1
        t90_start_unix = _ACS_TIME_UNIX_EPOCH + results["t90_window"][0]
        return results["s_counts"], results["b_counts"], t90_start_unix, results

    def plot_bayesian_blocks(self, results, change_points=True, save_path=None):
        """Summed light curve and Bayesian blocks of ``results``.

        ``results`` is the dict returned by ``analyze``. ``change_points``
        draws a line at every block edge. The figure is shown, or saved to
        ``save_path`` when given.
        """
        lc_sum = results["lc_sum"]
        lc_bayes = results["bb"].bb_lightcurve
        fig, ax = plt.subplots(figsize=(12, 5))
        _plot_rates(ax, lc_sum, 0.0, color="0.65", label="Light curve")
        _plot_rates(ax, lc_bayes, 0.0, color="C0", lw=2, label="Bayesian blocks")
        if change_points:
            _change_points(ax, lc_bayes, 0.0)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Counts / s")
        ax.legend()
        if save_path is None:
            _show(fig)
        else:
            fig.tight_layout()
            fig.savefig(save_path)
            plt.close(fig)

    def read_fits(self, fits_path, panels=PANEL_NAMES):
        """Step 1. One TimeBins light curve per panel, all on the same time grid.

        ``panels`` accepts the names in PANEL_NAMES or the legacy short keys;
        the returned dict is keyed by PANEL_NAMES, in that order.
        """
        requested = {panel_name(p) for p in panels}
        panels = [p for p in PANEL_NAMES if p in requested]
        with fits.open(fits_path) as hdul:
            # A file without the observation header must fail here.
            hdul[0].header["DATE-OBS"]
            data = hdul[1].data
            t_min = np.asarray(data["TIME"])
            exposure = np.asarray(data["TIMEDEL"][:, 0])
            counts = np.asarray(data["COUNT"])
        t_max = t_min + exposure
        return {
            p: TimeBins(counts[:, _PANEL_INDEX[p]], t_min, t_max, exposure)
            for p in panels
        }

    def analyze(
        self,
        light_curves,
        bin_method="t90",
        snr_threshold=3.5,
        p0=0.05,
        bkg_buffer=1.0,
        bkg_order=2,
        debug=False,
        plot_change_points=True,
        t0=None,
        trigger=None,
    ):
        """Steps 1-5 on a dict ``panel -> TimeBins``. Returns None on failure.

        ``t0``: time (ACS TIME, s) at the center of the debug plots; None
        centers them as by default. ``trigger``: time (ACS TIME, s) drawn as a
        green dashed line in the debug plots; None draws nothing.
        """
        if bin_method not in BIN_METHODS:
            raise ValueError(f"bin_method must be one of: {', '.join(BIN_METHODS)}")
        panels = list(light_curves)

        # 1. Summed light curve: d is the observed counts per bin.
        first = light_curves[panels[0]]
        d = sum(np.asarray(lc.counts, dtype=float) for lc in light_curves.values())
        lc_sum = TimeBins(d, first.lo_edges, first.hi_edges, first.exposure)
        if debug:
            self._debug_light_curves(light_curves, t0, trigger)

        gaussian = self.likelihood == "gaussian"

        # 2. Bayesian Blocks on the sum: signal window, and the T90 inside it.
        try:
            if gaussian:
                from gdt.core.temporal import BayesianBlocksLightcurve as GaussianBB
                sigma_sum = self._estimate_sigma(lc_sum)
                lc_bb = TimeBins(d, first.lo_edges, first.hi_edges, first.exposure,
                                 count_uncerts=sigma_sum)
                bb = GaussianBB(lc_bb, likelihood="gaussian")
                bb.compute_bayesian_blocks(p0=p0, **self.bb_kwargs)
            else:
                sigma_sum = None
                bb = BayesianBlocksLightcurve(lc_sum)
                bb.compute_bayesian_blocks(p0=p0)
            t90 = bb.duration(quantile=0.9)
            t90_err = bb.duration_error(0.9, nsamples=100)
            t90_window = tuple(float(t) for t in bb.quantile_range(quantile=0.9))
            signal_window = (float(bb.signal_range.tstart), float(bb.signal_range.tstop))
        except Exception as exc:
            print(f"WARNING: Bayesian blocks failed on the summed light curve: {exc}")
            return None
        if debug:
            if gaussian:
                print(f"[2] Gaussian likelihood: noise sigma of the summed light curve "
                      f"{np.median(sigma_sum):.2f} counts/bin ({self.sigma_method}), "
                      f"sqrt(median counts) = {np.sqrt(np.median(d)):.2f}")
            self._debug_bayesian_blocks(lc_sum, bb, t90, t90_err, t90_window, signal_window,
                                        plot_change_points, t0, trigger)

        # 3. Background of every panel. The whole signal window is excluded,
        #    not only the T90, so the burst tails do not enter the fit.
        try:
            bkg_fits = {
                p: self.fit_background(
                    lc, signal_window, bkg_buffer, bkg_order,
                    sigma=self._estimate_sigma(lc) if gaussian else None,
                )
                for p, lc in light_curves.items()
            }
        except (RuntimeError, ValueError) as exc:
            print(f"WARNING: background fit failed: {exc}")
            return None
        b = sum(fit["bkg_counts"] for fit in bkg_fits.values())
        if debug:
            self._debug_background(light_curves, bkg_fits, signal_window, bkg_buffer, t0, trigger)

        # Background-only variance of each summed bin, used by the SNR:
        # Poisson b, or the Gaussian noise sigma^2 of the summed light curve.
        var = sigma_sum**2 if gaussian else b

        # 4. Bins chosen once, on the summed d and b.
        if bin_method == "t90":
            selected = np.flatnonzero(_bins_overlapping(lc_sum, t90_window))
        elif bin_method == "snr_threshold":
            in_signal = _bins_overlapping(lc_sum, signal_window)
            selected = np.flatnonzero(in_signal & (_snr_var(d, b, var) > snr_threshold))
            if selected.size == 0:
                print(f"WARNING: no bin has SNR > {snr_threshold}. Panel counts will be zero.")
        else:
            selected = _select_greedy(d, b, _bins_overlapping(lc_sum, signal_window), var)
        snr = float(_snr_var(d[selected].sum(), b[selected].sum(), var[selected].sum()))
        if gaussian:
            in_t90 = _bins_overlapping(lc_sum, t90_window)
            significance = float(_snr_var(d[in_t90].sum(), b[in_t90].sum(), var[in_t90].sum()))
        else:
            significance = _li_ma_significance(lc_sum, t90_window)
        if debug:
            self._debug_selection(
                lc_sum, b, selected, snr, significance, bin_method, snr_threshold,
                t90_window, signal_window, var, t0, trigger,
            )

        # 5. The same bins on every panel.
        s_counts = {p: float(light_curves[p].counts[selected].sum()) for p in panels}
        b_counts = {p: float(bkg_fits[p]["bkg_counts"][selected].sum()) for p in panels}
        if debug:
            self._debug_panel_counts(panels, s_counts, b_counts)

        return {
            "panels": panels,
            "lc": light_curves,
            "lc_sum": lc_sum,
            "bb": bb,
            "signal_window": signal_window,
            "t90_window": t90_window,
            "t90": t90,
            "t90_err": t90_err,
            "bkg_fits": bkg_fits,
            "d": d,
            "b": b,
            "likelihood": self.likelihood,
            "sigma": sigma_sum,
            "bin_method": bin_method,
            "snr_threshold": snr_threshold if bin_method == "snr_threshold" else None,
            "selected_bins": selected,
            "snr": snr,
            "significance": significance,
            "s_counts": s_counts,
            "b_counts": b_counts,
        }

    def fit_background(self, lc, signal_window, buffer=0.0, order=2, sigma=None):
        """Polynomial fit of the bins fully outside the signal window +/- buffer.

        ``bkg_rate`` and ``bkg_counts`` are the model evaluated on every bin,
        ``mask_bkg`` marks the bins used in the fit. If ``sigma`` (Gaussian
        noise of every bin, in counts) is given, the fit is a weighted least
        squares with ``PolynomialGaussian`` instead of the Poisson ``Polynomial``.
        """
        excl_start = signal_window[0] - buffer
        excl_stop = signal_window[1] + buffer
        mask_bkg = (lc.hi_edges <= excl_start) | (lc.lo_edges >= excl_stop)
        if mask_bkg.sum() < order + 2:
            raise RuntimeError(
                f"Too few background bins ({mask_bkg.sum()}) for a polynomial of order {order}"
            )

        if sigma is None:
            model = Polynomial(
                counts=lc.counts[mask_bkg][:, np.newaxis],
                tstart=lc.lo_edges[mask_bkg],
                tstop=lc.hi_edges[mask_bkg],
                exposure=lc.exposure[mask_bkg],
            )
        else:
            from gdt.core.background.binned import PolynomialGaussian
            model = PolynomialGaussian(
                counts=np.asarray(lc.counts, dtype=float)[mask_bkg][:, np.newaxis],
                tstart=lc.lo_edges[mask_bkg],
                tstop=lc.hi_edges[mask_bkg],
                exposure=lc.exposure[mask_bkg],
                count_uncerts=np.asarray(sigma, dtype=float)[mask_bkg][:, np.newaxis],
            )
        model.fit(order=order)
        # interpolate() returns a rate of shape (N, 1).
        bkg_rate, _ = model.interpolate(tstart=lc.lo_edges, tstop=lc.hi_edges)
        bkg_rate = np.squeeze(bkg_rate)
        return {
            "model": model,
            "sigma": sigma,
            "mask_bkg": mask_bkg,
            "bkg_rate": bkg_rate,
            "bkg_counts": bkg_rate * lc.exposure,
        }

    # ------------------------------------------------------------------
    # Debug output: one print and one figure per pipeline step
    # ------------------------------------------------------------------

    def _debug_light_curves(self, light_curves, t_center=None, trigger=None):
        lc = next(iter(light_curves.values()))
        print("[1] Light curves")
        print(f"    {lc.size} bins, width {np.median(lc.exposure):.4g} s, "
              f"from {lc.lo_edges[0]:.3f} to {lc.hi_edges[-1]:.3f} s")
        for p, panel_lc in light_curves.items():
            print(f"    {p}: {panel_lc.counts.sum():.0f} counts")

        fig, axes, t0 = self._panel_grid("Step 1: panel light curves", lc, t_center)
        for ax, (p, panel_lc) in zip(axes, light_curves.items()):
            _plot_rates(ax, panel_lc, t0, **_LC_STYLE)
            _trigger_line(ax, trigger, t0)
            ax.set_title(p)
        _show(fig)

    def _debug_bayesian_blocks(self, lc_sum, bb, t90, t90_err, t90_window, signal_window,
                               plot_change_points=True, t_center=None, trigger=None):
        print("[2] Bayesian Blocks on the summed light curve")
        print(f"    {bb.bb_lightcurve.size} blocks")
        print(f"    signal window [{signal_window[0]:.3f}, {signal_window[1]:.3f}] s")
        print(f"    T90 window    [{t90_window[0]:.3f}, {t90_window[1]:.3f}] s")
        print(f"    T90 = {t90:.3f} s  (-{t90_err[0]:.3f} / +{t90_err[1]:.3f})")

        fig, ax, t0 = _t90_axes(t90_window, t_center)
        _signal_window_lines(ax, signal_window, t0)
        if plot_change_points:
            _change_points(ax, bb.bb_lightcurve, t0)
        _plot_rates(ax, lc_sum, t0, **_LC_STYLE, label="Summed counts")
        _plot_rates(ax, bb.bb_lightcurve, t0, color="red", lw=2, label="Bayesian blocks")
        _trigger_line(ax, trigger, t0)
        ax.set_title("Step 2: Bayesian Blocks, T90 and signal window")
        ax.legend()
        _show(fig)

    def _debug_background(self, light_curves, bkg_fits, signal_window, buffer, t_center=None,
                          trigger=None):
        print("[3] Background fit (bins outside the signal window +/- buffer)")
        for p, fit in bkg_fits.items():
            print(f"    {p}: {fit['mask_bkg'].sum()} bins in the fit, "
                  f"mean rate {fit['bkg_rate'].mean():.1f} counts/s")

        first = next(iter(light_curves.values()))
        fig, axes, t0 = self._panel_grid("Step 3: background fit (grey = excluded)", first, t_center)
        for ax, (p, lc) in zip(axes, light_curves.items()):
            _plot_rates(ax, lc, t0, **_LC_STYLE)
            ax.plot(lc.centroids - t0, bkg_fits[p]["bkg_rate"], **_BKG_STYLE)
            ax.axvspan(signal_window[0] - buffer - t0, signal_window[1] + buffer - t0,
                       color="0.85", zorder=0)
            _trigger_line(ax, trigger, t0)
            ax.set_title(p)
        _show(fig)

    def _debug_selection(self, lc_sum, b, selected, snr, significance, bin_method,
                         snr_threshold, t90_window, signal_window, var=None, t_center=None,
                         trigger=None):
        rule = f"{bin_method} (SNR > {snr_threshold})" if bin_method == "snr_threshold" else bin_method
        d_sel = lc_sum.counts[selected].sum()
        b_sel = b[selected].sum()
        print(f"[4] Bin selection on the summed light curve: {rule}")
        print(f"    {selected.size} bins, indices {selected.tolist()}")
        print(f"    d = {d_sel:.1f}, b = {b_sel:.1f}, SNR = {snr:.2f}")
        if self.likelihood == "gaussian":
            print(f"    Gaussian significance in the T90: {significance:.2f}")
        else:
            print(f"    Li & Ma significance in the T90: {significance:.2f}")
        # sum_s is the observed counts (S+B), sum_b the background, both summed over panels.
        bin_snr = _snr_var(lc_sum.counts, b, b if var is None else var)
        print(f"    {'time':>12}{'sum_s':>12}{'sum_b':>12}{'SNR':>10}")
        for i in selected:
            print(f"    {lc_sum.centroids[i]:>12.3f}{lc_sum.counts[i]:>12.1f}"
                  f"{b[i]:>12.1f}{bin_snr[i]:>10.2f}")

        fig, ax, t0 = _t90_axes(t90_window, t_center)
        _signal_window_lines(ax, signal_window, t0)
        _shade_bins(ax, lc_sum, selected, t0)
        _plot_rates(ax, lc_sum, t0, **_LC_STYLE, label="Summed counts")
        ax.plot(lc_sum.centroids - t0, b / lc_sum.exposure, **_BKG_STYLE, label="Summed background")
        _trigger_line(ax, trigger, t0)
        ax.set_title(f"Step 4: {rule}, {selected.size} bins, SNR = {snr:.2f}")
        ax.legend()
        _show(fig)

    def _debug_panel_counts(self, panels, s_counts, b_counts):
        print("[5] Counts in the selected bins")
        print(f"    {'panel':<10}{'S+B':>10}{'B':>10}{'S':>10}")
        for p in panels:
            s, b = s_counts[p], b_counts[p]
            print(f"    {p:<10}{s:>10.1f}{b:>10.1f}{s - b:>10.1f}")

        x = np.arange(len(panels))
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(x - 0.2, [s_counts[p] for p in panels], width=0.4, label="S+B")
        ax.bar(x + 0.2, [b_counts[p] for p in panels], width=0.4, label="B")
        ax.set_xticks(x, panels)
        ax.set_ylabel("Counts")
        ax.set_title("Step 5: counts per panel in the selected bins")
        ax.legend()
        _show(fig)

    def _panel_grid(self, title, lc, t_center=None):
        """3 x 2 panel figure, time measured from t_center (default: light-curve center)."""
        t0 = 0.5 * (lc.lo_edges[0] + lc.hi_edges[-1]) if t_center is None else t_center
        fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
        fig.suptitle(title)
        axes[0, 0].set_xlim(-30, 30)
        for ax in axes[-1]:
            ax.set_xlabel("Time - T0 [s]")
        for ax in axes[:, 0]:
            ax.set_ylabel("Counts / s")
        return fig, axes.flatten(), t0


def _show(fig):
    for ax in fig.axes:
        ax.xaxis.label.set_fontsize(_FONT_SIZE)
        ax.yaxis.label.set_fontsize(_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=_FONT_SIZE)
        if ax.get_legend() is not None:
            ax.legend(fontsize=_FONT_SIZE)
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def _plot_rates(ax, lc, t0, **kwargs):
    """Step plot of the rates of a TimeBins, with time shifted by t0."""
    edges = np.append(lc.lo_edges, lc.hi_edges[-1]) - t0
    ax.stairs(lc.rates, edges, baseline=None, **kwargs)


def _t90_axes(t90_window, t_center=None):
    """Figure centered on t_center (default: T90 center), +/- 5 s."""
    t0 = 0.5 * (t90_window[0] + t90_window[1]) if t_center is None else t_center
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(-5, 5)
    ax.set_xlabel("Time - T0 [s]")
    ax.set_ylabel("Counts / s")
    return fig, ax, t0


def _signal_window_lines(ax, signal_window, t0):
    """Black dashed lines at the signal-window start and stop, kept inside the axes."""
    ax.axvline(signal_window[0] - t0, ls="--", color="black", lw=1.5, label="tstart/tstop")
    ax.axvline(signal_window[1] - t0, ls="--", color="black", lw=1.5)
    pad = 1.0
    ax.set_xlim(min(-5.0, signal_window[0] - t0 - pad),
                max(5.0, signal_window[1] - t0 + pad))


def _trigger_line(ax, trigger, t0):
    """Green dashed vertical line at the trigger time, if given."""
    if trigger is not None:
        ax.axvline(trigger - t0, ls="--", color="green", lw=1.5, label="Trigger")


def _change_points(ax, lc_bayes, t0):
    """One purple line, half transparent, at every Bayesian-block edge."""
    edges = np.append(lc_bayes.lo_edges, lc_bayes.hi_edges[-1])
    label = "Change point"
    for t in edges:
        ax.axvline(t - t0, color="purple", alpha=0.5, lw=1, label=label)
        label = None


def _shade_bins(ax, lc, indices, t0):
    """Dark green full-height band over each run of consecutive selected bins."""
    label = "Selected bins"
    for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
        if run.size:
            ax.axvspan(lc.lo_edges[run[0]] - t0, lc.hi_edges[run[-1]] - t0,
                       color="#1b7f3b", alpha=0.6, zorder=1, label=label)
            label = None
