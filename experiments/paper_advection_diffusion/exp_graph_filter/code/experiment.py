"""
Experiment: Novel Graph Filter

This experiment demonstrates the use of advection-diffusion operators
for signal processing on directed graphs.
"""

import os
import json
from datetime import datetime

# Import necessary libraries
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Import gyraph modules
from gyraph.utils import np, load
from gyraph.constants import EPS

from gyraph.graphs import Graph
from gyraph.filters import (
    # PolynomialFilter,
    # DualPolynomialFilter,
    HilbertFilter,
    FaberFilter,
    DualChebyshevFilter,
    ARMAFilter,
)

from gyraph.surrogates import Surrogate

# Get the directory of this script for relative paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(EXPERIMENT_DIR, "results")

# Fixed style per filter, so a filter keeps its look whether or not GRI/ARMA are shown.
# Colors are from the Okabe-Ito colorblind-safe palette.
FILTER_STYLES = {
    "GSO-P": dict(color="#0072B2", marker="o", linestyle="-"),  # blue
    "GS": dict(color="#D55E00", marker="s", linestyle="-"),  # vermillion
    "GR": dict(color="#009E73", marker="^", linestyle="-"),  # bluish green
    "GRI": dict(color="#CC79A7", marker="D", linestyle="-"),  # reddish purple
    "GSO-R": dict(color="#E69F00", marker="v", linestyle="-"),  # orange
}

SP_RC = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "ytick.minor.visible": True,
    "lines.linewidth": 1.2,
    "lines.markersize": 3,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}


def run(
    save_results: bool = True, verbose: bool = True, recompute: bool = False
) -> dict:
    """
    Run the graph filter experiment.

    Parameters
    ----------
    save_results : bool
        Whether to save results to the results directory.
    verbose : bool
        Whether to print progress information.

    Returns
    -------
    dict
        Dictionary containing experiment results.
    """
    from gyraph.utils import (
        load_json,
        configure_experiment_logging,
        set_library_log_levels,
    )

    # Set up logging
    logger = configure_experiment_logging(
        experiment_name="graph_filter",
        verbose=verbose,
        log_file=None
        if not save_results
        else os.path.join(RESULTS_DIR, "graph_filter.log"),
        results_dir=RESULTS_DIR if save_results else None,
    )

    # Suppress noisy libraries
    if not verbose:
        set_library_log_levels("ERROR")

    logger.info("=" * 60)
    logger.info("Experiment: Novel Graph Filter")
    logger.info("=" * 60)

    # Configuration
    config = load_json(os.path.join(EXPERIMENT_DIR, "config", "config.json"))

    logger.info(f"\nConfiguration: {config}")

    experiments = Experiments(
        config, verbose=verbose, logger=logger, recompute=recompute
    )

    fig_observe = (
        experiments.observe_harmonics()
    )  # Optional: visualize the harmonics before running the main experiments

    results_figs_pairs, results_figs = experiments.run_experiment_all_windows()

    results = {
        "config": config,
        "timestamp": datetime.now().isoformat(),
    }

    if save_results:
        os.makedirs(RESULTS_DIR, exist_ok=True)

        fig_observe.savefig(
            os.path.join(RESULTS_DIR, "first_harmonics.png"),
            dpi=300,
            bbox_inches="tight",
        )

        for key, (fig, figbis) in results_figs_pairs.items():
            fig.savefig(
                os.path.join(
                    RESULTS_DIR, f"{key}_{config['approx_order']}_spectral_response.png"
                ),
                dpi=300,
                bbox_inches="tight",
            )
            figbis.savefig(
                os.path.join(
                    RESULTS_DIR, f"{key}_{config['approx_order']}_graph_signals.png"
                ),
                dpi=300,
                bbox_inches="tight",
            )

        for key, fig in results_figs.items():
            fig.savefig(
                os.path.join(RESULTS_DIR, f"{key}_spectral_response.png"),
                dpi=300,
                bbox_inches="tight",
            )

        results_file = os.path.join(RESULTS_DIR, "experiment_results.json")
        with open(results_file, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"\nResults saved to: {RESULTS_DIR}")

    logger.info("\n" + "=" * 60)
    logger.info("Experiment completed successfully!")
    logger.info("=" * 60)


class Experiments:
    def __init__(
        self, config: dict, verbose: bool = True, logger=None, recompute: bool = False
    ):
        self.config = config
        self.verbose = verbose
        self.logger = logger
        self.recompute = recompute
        self.fontsize = 8

        # Define Locations and Boundaries
        zone, day, _ = config["zone"], config["day"], config["param"]

        def create_dic_borne(N, S, W, E):
            dic = {"uly": N, "lry": S, "ulx": W, "lrx": E}
            return dic

        DOMAINS = {
            "NW": create_dic_borne(51.896, 46.25, -5.842, 2),
            "SE": create_dic_borne(46.25, 41.1, 2, 9.842),
        }

        # Coordinates of studied area boundaries
        lllat = DOMAINS[zone]["lry"]  # lower left latitude
        urlat = DOMAINS[zone]["uly"]  # upper right latitude
        lllon = DOMAINS[zone]["ulx"]  # lower left longitude
        urlon = DOMAINS[zone]["lrx"]  # upper right longitude
        self.extent = [lllon, urlon - 2, lllat + 1, urlat]

        # Load graph data
        meta = load(
            os.path.join(
                "./data",
                "temperature_cotedazure_graph_data",
                "SE2018_windows",
                zone + day + "_graphinfos_2018-01-01T01:00:00-2018-12-31T01:00:00.pkl",
            )
        )

        # Create graph and set advection-diffusion operator
        self.graph = Graph(adj_matrix=meta["adj"], pos=meta["position"])
        # self.graph.set_operator("advection_diffusion", normalize="left")
        self.graph.set_operator("advection_diffusion")

        self.GSO_polynomial_filter = FaberFilter(
            self.graph,
            order=self.graph.N,
            scale_operator=1.0,
        )

        self.GAGD_polynomial_filter = DualChebyshevFilter(
            self.graph, order=self.graph.N, scale_operator=1.0, filter_type="GAGD"
        )
        self.GQAD_polynomial_filter = DualChebyshevFilter(
            self.graph, order=self.graph.N, scale_operator=1.0, filter_type="GQAD"
        )
        self.GQDA_polynomial_filter = DualChebyshevFilter(
            self.graph, order=self.graph.N, scale_operator=1.0, filter_type="GQDA"
        )

        # Rational (ARMA) filter, which spends its coefficients on a ratio of
        # two polynomials instead of a single one. The balance in budget of order for prefilter and postfilter is equal.
        self.ARMA_filter = ARMAFilter(
            self.graph, order=self.graph.N, scale_operator=1.0, n_iter=100
        )

        # Create Ideal Spectral Windows
        nimaginaries = self.graph.operator.imaginaries.sum()
        factor = 7
        self.ideal_low = np.zeros(self.graph.N)
        pad = (
            0
            if self.graph.N // factor
            < self.graph.operator.conjugate_frequency(self.graph.N // factor)
            else 1
        )
        self.ideal_low[: self.graph.N // factor + pad] = 1

        factor = 7
        self.ideal_low2 = np.zeros(self.graph.N)
        # check that the self.graph.N // factor is less than the number of imaginaries
        assert (
            self.graph.N // factor
        ) < nimaginaries, "Factor is too small for the number of imaginaries"
        pad = (
            1
            if self.graph.N // factor
            < self.graph.operator.conjugate_frequency(self.graph.N // factor)
            else 0
        )
        self.ideal_low2[
            self.graph.operator.angular_order[: self.graph.N // factor + pad]
        ] = 1

        phase_factor = 6
        # self.logger.info(
        #     np.angle(self.graph.operator.V)[self.graph.operator.angular_order]
        # )
        self.ideal_shift = np.exp(1j * np.angle(self.graph.operator.V) * phase_factor)

        surrogate = Surrogate(self.graph)
        hilbert = HilbertFilter(self.graph)
        self.random_shift = np.diag(surrogate.randomizer_phase(self.graph.N, seed=99))
        self.hilbert_shift = np.diag(hilbert.hilbert_filter())

    def observe_harmonics(self):
        ang_indices = [1, 3, 5]
        rad_indices = [0, 1, 2]

        fig, ax = plt.subplots(
            2, 3, figsize=(10, 3), subplot_kw={"projection": ccrs.PlateCarree()}
        )
        labels = ["eigenvector 1", "eigenvector 2", "eigenvector 3"]
        for i in range(3):
            ax[0, i].scatter(
                self.graph.pos[:, 1],
                self.graph.pos[:, 0],
                10,
                c=self.graph.operator.U[
                    :, self.graph.operator.angular_order[ang_indices[i]]
                ].real,
                cmap="jet",
                edgecolors="k",
                linewidth=0.5,
            )
            if labels:
                ax[0, i].set_title("Arg. " + labels[i], fontsize=self.fontsize - 2)

            ax[0, i].coastlines(resolution="10m", linewidth=1)
            ax[0, i].add_feature(cfeature.BORDERS.with_scale("10m"))

            # Show only the area we defined
            ax[0, i].set_extent(self.extent)

        for i in range(3):
            ax[1, i].scatter(
                self.graph.pos[:, 1],
                self.graph.pos[:, 0],
                10,
                c=self.graph.operator.U[:, rad_indices[i]].real,
                cmap="jet",
                edgecolors="k",
                linewidth=0.5,
            )
            if labels:
                ax[1, i].set_title("Mod. " + labels[i], fontsize=self.fontsize - 2)

            ax[1, i].coastlines(resolution="10m", linewidth=1)
            ax[1, i].add_feature(cfeature.BORDERS.with_scale("10m"))

            # Show only the area we defined
            ax[1, i].set_extent(self.extent)

        fig.tight_layout()
        if not self.verbose:
            plt.close()
        plt.show()

        return fig

    def run_experiment_all_windows(self):
        # Two figures per window for the fixed-order comparison, one figure per
        # window for the error-versus-order comparison.
        results = {}
        results_orders = {}

        # For fixed order, visualization approximation on spectrum
        self.logger.info("\nRunning experiment for Ideal Lowpass Filter...")
        fig1, fig1bis = self.run_experiment(
            self.ideal_low,
            low_mask=self.ideal_low.astype(bool),
            spectrum_ordering="radial",
            label="Ideal Modulus Lowpass",
        )
        results["ideal_low"] = fig1, fig1bis

        self.logger.info("\nRunning experiment for Ideal Lowpass Filter (Angular)...")
        fig2, fig2bis = self.run_experiment(
            self.ideal_low2,
            low_mask=self.ideal_low2[self.graph.operator.angular_order].astype(bool),
            spectrum_ordering="angular",
            label="Ideal Argument Lowpass",
        )
        results["ideal_low2"] = fig2, fig2bis

        self.logger.info("\nRunning experiment for Ideal Shift Filter...")
        fig3, fig3bis = self.run_experiment(self.ideal_shift, label="Ideal Shift")
        results["ideal_shift"] = fig3, fig3bis

        self.logger.info("\nRunning experiment for Random Shift Filter...")
        fig4, fig4bis = self.run_experiment(
            self.random_shift, label="Random Shift", spectrum_ordering="angular"
        )
        results["random_shift"] = fig4, fig4bis

        self.logger.info("\nRunning experiment for Hilbert Shift Filter...")
        fig5, fig5bis = self.run_experiment(
            self.hilbert_shift, label="Hilbert Shift", spectrum_ordering="angular"
        )
        results["hilbert_shift"] = fig5, fig5bis

        # For varying order, approximation of spectrum, visualized as magnitude and phase loss
        self.logger.info("\nRunning experiment for Ideal Lowpass Filter...")
        fig6 = self.run_experiment_approximation_orders(
            self.ideal_low,
            title_label="Ideal Modulus Lowpass",
        )
        results_orders["ideal_low"] = fig6

        self.logger.info("\nRunning experiment for Ideal Lowpass Filter (Angular)...")
        fig7 = self.run_experiment_approximation_orders(
            self.ideal_low2, title_label="Ideal Argument Lowpass"
        )
        results_orders["ideal_low2"] = fig7

        self.logger.info("\nRunning experiment for Ideal Shift Filter...")
        fig8 = self.run_experiment_approximation_orders(
            self.ideal_shift, title_label="Ideal Shift"
        )
        results_orders["ideal_shift"] = fig8

        self.logger.info("\nRunning experiment for Random Shift Filter...")
        fig9 = self.run_experiment_approximation_orders(
            self.random_shift, title_label="Random Shift"
        )
        results_orders["random_shift"] = fig9

        self.logger.info("\nRunning experiment for Hilbert Shift Filter...")
        fig10 = self.run_experiment_approximation_orders(
            self.hilbert_shift, title_label="Hilbert Shift"
        )
        results_orders["hilbert_shift"] = fig10

        return results, results_orders

    def _candidate_filters(self):
        """
        The filters compared in the figures: the object, the label it is drawn
        under, and the pseudo-inverse cutoff it needs.

        Both `run_experiment` and `run_experiment_approximation_orders` read
        this list, so a filter always appears in the same order, under the same
        label, and (through FILTER_STYLES) with the same colour and marker.
        """
        candidates = [
            (self.GSO_polynomial_filter, "GSO-P", 1e-12),
            (self.GAGD_polynomial_filter, "GS", 1e-6),
            (self.GQAD_polynomial_filter, "GR", 1e-6),
        ]
        if self.config.get("show_gqda", False):
            candidates.append((self.GQDA_polynomial_filter, "GRI", 1e-6))
        if self.config.get("show_arma", False):
            # 1e-13 rather than a looser cutoff: see the note in the
            # README. Truncating singular values in the ARMA design distorts
            # the denominator fit and makes its error curve climb with the
            # order instead of settling. Below 1e-13 the curves stop moving.
            candidates.append((self.ARMA_filter, "GSO-R", 1e-13))
        return candidates

    def _markevery(self, n_points, n_markers=10):
        """Which points carry a marker, so curves stay readable when dense."""
        positions = np.linspace(0, n_points - 1, n_markers).round().astype(int)
        return np.unique(positions).tolist()

    def run_experiment(
        self,
        spectral_window,
        low_mask=None,
        spectrum_ordering="radial",
        label="Spectral Window",
        figsize=(7, 2.6),
    ):
        order = self.config["approx_order"]
        if order > self.graph.N:
            order = self.graph.N

        # Approximate the desired response with every filter in turn.
        predictions = {}
        for graph_filter, curve_label, rcond in self._candidate_filters():
            if curve_label in ("GS", "GSO-R"):
                vdm, coefs = graph_filter.get_polynomial_coefficients(
                    spectral_window, order // 2 + 1, rcond=rcond
                )
            else:
                vdm, coefs = graph_filter.get_polynomial_coefficients(
                    spectral_window, order, rcond=rcond
                )
            predictions[curve_label] = vdm @ coefs

        # The magnitude plot follows whichever ordering the window was built in.
        angular_order = self.graph.operator.angular_order
        reorder = (
            (lambda values: values)
            if spectrum_ordering == "radial"
            else (lambda values: values[angular_order])
        )
        frequency_index = np.arange(self.graph.N)

        with plt.rc_context(SP_RC):
            fig1 = plt.figure(figsize=figsize, constrained_layout=True)
            # The polar panel stays square whatever room it gets, so the
            # magnitude panel is given the width it would otherwise waste.
            grid = fig1.add_gridspec(1, 2, width_ratios=[1, 1.7])
            ax_phase = fig1.add_subplot(grid[0], projection="polar")
            ax_mag = fig1.add_subplot(grid[1])

            self._plot_phase_histogram(ax_phase, spectral_window, predictions, label)

            # The ideal response is drawn as a filled silhouette rather than a
            # thin line: filled, its shape is read at a glance, and a filter
            # that follows it stays on the edge of the shaded area while one
            # that does not wanders off it.
            ideal_magnitude = reorder(np.abs(spectral_window))
            ax_mag.fill_between(
                frequency_index,
                ideal_magnitude,
                step="mid",
                color="0.87",
                linewidth=0,
                zorder=0,
            )
            ax_mag.plot(
                frequency_index,
                ideal_magnitude,
                label="Ideal",
                color="black",
                linewidth=1.8,
                drawstyle="steps-mid",
                zorder=2,
            )

            markevery = self._markevery(self.graph.N)
            for curve_label, prediction in predictions.items():
                magnitude = reorder(np.abs(prediction))

                # One number per filter: its average distance to the ideal,
                # the same measure the order sweep plots.
                # distance = self._distance_magntiude(
                #     np.abs(prediction), np.abs(spectral_window)
                # )
                ax_mag.plot(
                    frequency_index,
                    magnitude + EPS,
                    label=f"{curve_label}",
                    markevery=markevery,
                    markerfacecolor="none",
                    markeredgewidth=1.0,
                    clip_on=False,
                    zorder=3,
                    alpha=0.9,
                    linewidth=0.9,
                    **FILTER_STYLES[curve_label],
                )

            ordering_label = "Modulus" if spectrum_ordering == "radial" else "Argument"
            ax_mag.set_xlabel(rf"Frequency index ({ordering_label})")
            ax_mag.set_ylabel("Magnitude")
            ax_mag.margins(x=0.02, y=0.08)
            ax_mag.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax_mag.grid(which="major", linestyle=":", linewidth=0.5, color="0.7")

            handles, curve_labels = ax_mag.get_legend_handles_labels()
            fig1.legend(
                handles,
                curve_labels,
                loc="outside lower center",
                ncol=len(curve_labels),
                frameon=False,
                handlelength=2.5,
                columnspacing=1.2,
            )
            fig1.suptitle(f"Approximation of {label}")
        if not self.verbose:
            plt.close()
        plt.show()

        # ── Second figure: the same filters applied to an actual signal ──
        if label in ("Ideal Shift", "Random Shift", "Hilbert Shift"):
            initial_signal = self.graph.operator.inverseGFT(
                np.exp(-0.1 * np.arange(self.graph.N))
            ).real
        else:
            initial_signal = self.graph.operator.inverseGFT(np.ones(self.graph.N)).real

        initial_coefs = self.graph.operator.GFT(initial_signal)

        signals = [initial_signal]
        signal_labels = ["Initial Signal"]

        signals.append(
            self.graph.operator.inverseGFT(spectral_window * initial_coefs).real
        )
        signal_labels.append(label)

        for curve_label, prediction in predictions.items():
            signals.append(
                self.graph.operator.inverseGFT(prediction * initial_coefs).real
            )
            signal_labels.append(curve_label)

        # The heat kernel used to close the row; leaving it out gives the
        # initial signal, the desired response and the four filters, which
        # fills a two by three grid exactly.
        desired_signal = signals[1]
        fig2 = self.plot_temperatures(
            [signal[:, None] for signal in signals],
            0,
            self.graph.pos,
            vmin=desired_signal.min(),
            vmax=desired_signal.max(),
            labels=signal_labels,
        )

        return fig1, fig2

    def _plot_phase_histogram(self, ax, spectral_window, predictions, window_label):
        """
        Polar histogram of the phases of each approximated response.

        Every bar counts how many graph frequencies an approximation sends to
        that angle. The desired response is drawn inwards (negative counts) and
        the approximations outwards, so the two can be compared at a glance.
        """
        angular_order = self.graph.operator.angular_order
        complex_only = self.graph.operator.imaginaries[angular_order]

        # The desired response first, then one curve per filter.
        curves = [("", np.angle(spectral_window)[angular_order])]
        for curve_label, prediction in predictions.items():
            phases = np.angle(prediction)[angular_order]
            phases[np.abs(phases) >= np.pi * 0.9] = np.nan  # drop wrapped extremes
            curves.append((curve_label, phases))

        n_bins = 60
        for curve_label, phases in curves:
            angles = np.nan_to_num(phases[complex_only][::2])

            # Nudge the curves apart, except where the angles are exact.
            if window_label != "Ideal Shift":
                np.random.seed(99)
                if curve_label == "GS":
                    angles += np.random.uniform(0, 0.05, size=angles.shape)
                elif curve_label == "GR":
                    angles -= np.random.uniform(0, 0.05, size=angles.shape)
                else:
                    angles += np.random.uniform(-0.05, 0.05, size=angles.shape)

            counts, bin_edges = np.histogram(angles, bins=n_bins, range=(-np.pi, np.pi))
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

            # Bar heights, squashed so that one dominant angle does not hide
            # the rest. The desired response points inwards.
            if window_label == "Ideal Shift":
                counts = counts ** (0.3)
                if curve_label == "":
                    heights = -counts / counts.sum() * 1.3
                elif curve_label in ("GS", "GR"):
                    heights = counts / counts.sum() * 1.3
                else:
                    heights = counts / counts.sum() * 0.6
            else:
                if curve_label in ("GS", "GR"):
                    heights = counts / counts.sum() * 0.15
                elif curve_label == "":
                    heights = -counts / counts.sum() * 0.25
                else:
                    counts = counts ** (0.3)
                    heights = counts / counts.sum() * 1.5

            color = (
                "black" if curve_label == "" else FILTER_STYLES[curve_label]["color"]
            )
            ax.bar(
                bin_centers,
                heights,
                width=(2 * np.pi) / n_bins,
                bottom=0.4,
                color=color,
                alpha=1.0 if curve_label == "" else 0.4,
                edgecolor="black",
                linewidth=0.5,
            )

        ax.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
        ax.set_xticklabels([rf"{degrees}$^\circ$" for degrees in np.arange(0, 360, 45)])
        ax.set_yticks([])  # the radius only carries counts, not a quantity to read
        ax.set_ylim(0, 0.66)
        ax.grid(which="major", linestyle=":", linewidth=0.5, color="0.7")
        ax.set_rlabel_position(ax.get_rlabel_position() + 145)

    def _distance_magntiude(self, mag_pred, mag_gt):
        """
        Compute the distance between the predicted and ground truth signals in terms of magnitude.

        Parameters
        ----------
        pred : np.ndarray
            Predicted signal.
        ground_truth : np.ndarray
            Ground truth signal.

        Returns
        -------
        tuple
            A tuple containing the magnitude distance.
        """
        mag_distance = np.abs(mag_pred - mag_gt)
        mag_distance[np.abs(mag_gt) > EPS] = mag_distance[np.abs(mag_gt) > EPS] / (
            np.abs(mag_gt)[np.abs(mag_gt) > EPS] + EPS
        )  # Relative magnitude distance
        mag_distance = mag_distance.sum() / len(
            mag_distance
        )  # Average magnitude distance

        return mag_distance

    def _distance_phase(self, z_pred, z_gt, signed=False, eps=1e-12, debug=False):
        """Wrapped angular difference between paired complex entries.

        Returns values in (-pi, pi] if signed, else [0, pi].
        Entries where either value is ~0 have no defined phase and are returned as NaN.
        """
        z_pred = np.asarray(z_pred)
        z_gt = np.asarray(z_gt)
        delta = np.angle(z_pred * np.conj(z_gt))
        if not signed:
            delta = np.abs(delta)
        negligible_gain_pred = np.abs(z_pred).max() * eps
        negligible_gain_gt = np.abs(z_gt).max() * eps

        valid = (np.abs(z_pred) > negligible_gain_pred) & (
            np.abs(z_gt) > negligible_gain_gt
        )

        phase_distance = np.where(valid, delta, np.nan)
        phase_distance = np.where(
            phase_distance > (np.pi * (1 - EPS)), 0, phase_distance
        )  # Sign flips due to poor approximation of magnitude can produce large phase errors; ignore them.
        if debug:
            import matplotlib.pyplot as plt

            plt.hist(phase_distance, bins=50, color="gray", alpha=0.7)

            plt.xscale("symlog")
            plt.show()

        phase_distance = np.nanmean(
            np.abs(phase_distance)
        )  # Average phase distance, ignoring NaNs
        return phase_distance

    def run_experiment_approximation_orders(
        self,
        spectral_window,
        title_label="Spectral Window",
    ):
        # orders = np.linspace(2, self.graph.N, num=50, dtype=int)
        orders = np.linspace(1, 50, num=50, dtype=int)
        ground_truth_mag = np.abs(spectral_window)

        candidate_filters = self._candidate_filters()
        results = {curve_label: [] for _, curve_label, _ in candidate_filters}

        for order in orders:
            for graph_filter, curve_label, rcond in candidate_filters:
                if curve_label in ("GS", "GSO-R"):
                    vdm, coefs = graph_filter.get_polynomial_coefficients(
                        spectral_window, order // 2 + 1, rcond=rcond
                    )
                else:
                    vdm, coefs = graph_filter.get_polynomial_coefficients(
                        spectral_window, order, rcond=rcond
                    )
                pred = vdm @ coefs

                # Prepare (magnitude) data
                mag = np.abs(pred)

                # Compute distances
                mag_distance = self._distance_magntiude(mag, ground_truth_mag)
                phase_distance = self._distance_phase(pred, spectral_window, eps=EPS)
                # if curve_label in ("GR"):
                #     phase_distance = self._distance_phase(pred, spectral_window, debug=order==12, eps=EPS)
                # else:

                results[curve_label].append(
                    [mag_distance, phase_distance, np.sum(np.abs(coefs) > EPS)]
                )

        with plt.rc_context(SP_RC):
            fig, axes = plt.subplots(1, 2, figsize=(7, 1.8), constrained_layout=True)
            markevery = self._markevery(len(orders))

            for _, curve_label, _ in candidate_filters:
                results_array = np.asarray(results[curve_label])
                for k, ax in enumerate(axes):
                    # Solid lines here: the markers already tell the curves
                    # apart and they rarely overlap in this figure.
                    ax.plot(
                        # results_array[:, 2],
                        orders,
                        results_array[:, k],
                        label=curve_label,
                        markevery=markevery,
                        markerfacecolor="none",
                        markeredgewidth=1.0,
                        clip_on=False,
                        zorder=3,
                        **{**FILTER_STYLES[curve_label], "linestyle": "-"},
                        linewidth=1.0,
                    )

            for ax, ylabel in zip(axes, ["MAE - Magnitude", "MAE - Phase"]):
                ax.set_xlabel(r"Nb. coefficients")
                ax.set_ylabel(ylabel)
                ax.margins(x=0.03, y=0.08)  # 3% padding left/right, 8% top/bottom
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                ax.grid(which="major", linestyle=":", linewidth=0.5, color="0.7")

            # handles, lbls = axes[0].get_legend_handles_labels()
            # fig.legend(
            #     handles,
            #     lbls,
            #     loc="outside lower center",
            #     ncol=len(lbls),
            #     frameon=False,
            #     handlelength=2.5,
            #     columnspacing=1.2,
            # )
            # fig.suptitle(f"Approximation of {title_label}")
        if not self.verbose:
            plt.close()
        plt.show()

        return fig

    def plot_temperatures(
        self, sigs, index, positions, vmin=None, vmax=None, labels=None
    ):
        # Two rows wide enough to hold every signal; any leftover cell is hidden.
        ncol = int(np.ceil(len(sigs) / 2))
        fig, ax = plt.subplots(
            2,
            ncol,
            figsize=(1.95 * ncol, 2.9),
            subplot_kw={"projection": ccrs.PlateCarree()},
            constrained_layout=True,
        )

        # Plot the data
        for i, sig in enumerate(sigs):
            if len(sigs) == 1:
                ax.scatter(
                    positions[:, 1],
                    positions[:, 0],
                    10,
                    c=sig[:, index],
                    cmap="jet",
                    vmin=vmin,
                    vmax=vmax,
                    edgecolors="k",
                    linewidth=0.5,
                )
                if labels:
                    ax.set_title(labels[i], fontsize=self.fontsize - 2)
                ax.coastlines(resolution="10m", linewidth=1)
                ax.add_feature(cfeature.BORDERS.with_scale("10m"))
                # Show only the area we defined
                ax.set_extent(self.extent)

            else:
                n, c = i // ncol, i % ncol
                dots = ax[n, c].scatter(
                    positions[:, 1],
                    positions[:, 0],
                    9,
                    c=sig[:, index],
                    cmap="RdYlBu_r",
                    vmin=vmin,
                    vmax=vmax,
                    edgecolors="black",
                    linewidth=0.25,
                )
                if labels:
                    ax[n, c].set_title(labels[i], fontsize=self.fontsize)

                # The coastline is context, not data: keep it thin and grey so
                # the station values stay the loudest thing on the map.
                ax[n, c].coastlines(resolution="10m", linewidth=0.5, color="0.45")
                ax[n, c].add_feature(
                    cfeature.BORDERS.with_scale("10m"), linewidth=0.4, edgecolor="0.65"
                )

                # Show only the area we defined
                ax[n, c].set_extent(self.extent)

        if len(sigs) > 1:
            for leftover in ax.flat[len(sigs) :]:
                leftover.set_visible(False)

            # One scale bar for the whole grid: every panel is on the same
            # limits, so repeating it per panel would say nothing new.
            cbar = fig.colorbar(
                dots, ax=ax, location="right", fraction=0.02, pad=0.01, aspect=30
            )
            cbar.ax.tick_params(labelsize=self.fontsize - 2, length=2)
            cbar.outline.set_visible(False)
        if not self.verbose:
            plt.close()
        plt.show()

        return fig


if __name__ == "__main__":
    run()
