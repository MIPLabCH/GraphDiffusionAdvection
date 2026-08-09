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
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Import gyraph modules
from gyraph.utils import np, load
from gyraph.constants import EPS

from gyraph.graphs import Graph
from gyraph.filters import (
    PolynomialFilter,
    DualPolynomialFilter,
    HilbertFilter,
    SpectralFilter,
)
from gyraph.surrogates import Surrogate

# Get the directory of this script for relative paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(EXPERIMENT_DIR, "results")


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

    results_figs = experiments.run_experiment_all_windows()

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

        for key, (fig, figbis) in results_figs.items():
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
        self.graph.set_operator("advection_diffusion", normalize="left")

        self.GSO_polynomial_filter = PolynomialFilter(
            self.graph, order=self.config["maximal_order"]
        )
        self.GAGD_polynomial_filter = DualPolynomialFilter(
            self.graph, order=self.config["maximal_order"], filter_type="GAGD"
        )
        self.GQAD_polynomial_filter = DualPolynomialFilter(
            self.graph, order=self.config["maximal_order"], filter_type="GQAD"
        )
        self.GQDA_polynomial_filter = DualPolynomialFilter(
            self.graph, order=self.config["maximal_order"], filter_type="GQDA"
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
        self.logger.info(
            np.angle(self.graph.operator.V)[self.graph.operator.angular_order]
        )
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
        labels = ["harmonic 1", "harmonic 2", "harmonic 3"]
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
                ax[0, i].set_title("Ang. " + labels[i], fontsize=self.fontsize - 2)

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
                ax[1, i].set_title("Rad. " + labels[i], fontsize=self.fontsize - 2)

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
        results = {}

        self.logger.info("\nRunning experiment for Ideal Lowpass Filter...")
        fig1, fig1bis = self.run_experiment(
            self.ideal_low,
            low_mask=self.ideal_low.astype(bool),
            spectrum_ordering="radial",
            label="Ideal Lowpass (D)",
            figsize=(5, 1.5),
        )
        results["ideal_low"] = fig1, fig1bis

        self.logger.info("\nRunning experiment for Ideal Lowpass Filter (Angular)...")
        fig2, fig2bis = self.run_experiment(
            self.ideal_low2,
            low_mask=self.ideal_low2[self.graph.operator.angular_order].astype(bool),
            spectrum_ordering="angular",
            label="Ideal Lowpass (A)",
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

        return results

    def run_experiment(
        self,
        spectral_window,
        low_mask=None,
        spectrum_ordering="radial",
        label="Spectral Window",
        figsize=(7, 1.5),
    ):
        order = self.config["approx_order"]
        # GSO Filter
        vdm, coefs = self.GSO_polynomial_filter.get_polynomial_coefficients(
            spectral_window, order, rcond=1e-10
        )
        pred1 = vdm @ coefs

        # GA-GD Filter
        vdm, coefs = self.GAGD_polynomial_filter.get_polynomial_coefficients(
            spectral_window, order, rcond=1e-10
        )
        pred2 = vdm @ coefs

        # GQAD Filter
        vdm, coefs = self.GQAD_polynomial_filter.get_polynomial_coefficients(
            spectral_window, order, rcond=1e-10
        )
        pred3 = vdm @ coefs

        # Improved frequency-response plot (phase + magnitude) with band shading and clearer styling
        markersize = 2.5

        # Prepare angular (phase) data (ordered by angular_order) and unwrap for continuity
        ang1 = np.angle(pred1)[self.graph.operator.angular_order]
        ang2 = np.angle(pred2)[self.graph.operator.angular_order]
        ang3 = np.angle(pred3)[self.graph.operator.angular_order]

        # Remove extreme wrapped values (keep consistent with previous logic) then unwrap
        ang1[np.abs(ang1) >= np.pi * 0.9] = np.nan
        ang2[np.abs(ang2) >= np.pi * 0.9] = np.nan
        ang3[np.abs(ang3) >= np.pi * 0.9] = np.nan

        # Prepare (magnitude) data
        rad_idx = np.arange(self.graph.N)
        if spectrum_ordering == "radial":
            mag1 = np.abs(pred1) + EPS
            mag2 = np.abs(pred2) + EPS
            mag3 = np.abs(pred3) + EPS
        elif spectrum_ordering == "angular":
            mag1 = np.abs(pred1)[self.graph.operator.angular_order] + EPS
            mag2 = np.abs(pred2)[self.graph.operator.angular_order] + EPS
            mag3 = np.abs(pred3)[self.graph.operator.angular_order] + EPS

        fig1 = plt.figure(figsize=figsize)
        ax_phase = fig1.add_subplot(121, projection="polar")

        # Phase plot (angular ordering)
        gt = np.angle(spectral_window)[self.graph.operator.angular_order]
        labels = ["", "GSO", "GS", "GR"]
        markers = ["o", "s", "^", "x"]
        markers = [None] * 4  # Disable markers for cleaner look
        signals = [gt, ang1, ang2, ang3]
        colors = ["black", "red", "blue", "green"]

        for lbl, _, sig, color in zip(labels, markers, signals, colors):
            real_mask = self.graph.operator.imaginaries[
                self.graph.operator.angular_order
            ]
            angles = np.nan_to_num(sig[real_mask][::2])
            if (
                label != "Ideal Shift"
            ):  # Only jitter non-ideal filters for better visualization
                np.random.seed(99)
                # Slightly jitter angles for better visualization
                if lbl == "GS":
                    angles += np.random.uniform(0, 0.05, size=angles.shape)
                elif lbl == "GR":
                    angles -= np.random.uniform(0, 0.05, size=angles.shape)
                else:
                    angles += np.random.uniform(-0.05, 0.05, size=angles.shape)

            if lbl == "":
                alpha = 1
                lw = 2.5
            else:
                alpha = 0.8
                lw = 2.5
            # Replace KDE with a simple histogram of angular occurrences at fixed height
            nbins = 60
            counts, bin_edges = np.histogram(angles, bins=nbins, range=(-np.pi, np.pi))
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

            # For visualization purposes
            if label == "Ideal Shift":
                counts = counts ** (0.3)  # reduce dynamic range for better
                if lbl == "":
                    counts_normalized = -counts / counts.sum() * 1.3
                elif lbl in ["GS", "GR"]:
                    counts_normalized = counts / counts.sum() * 1.3
                else:
                    counts_normalized = counts / counts.sum() * 0.6
            else:
                if lbl in ["GS", "GR"]:
                    counts_normalized = counts / counts.sum() * 0.15
                elif lbl == "":
                    counts_normalized = -counts / counts.sum() * 0.25  #
                else:
                    counts = counts ** (0.3)
                    counts_normalized = counts / counts.sum() * 1.5

            ax_phase.bar(
                bin_centers,
                counts_normalized,
                width=(2 * np.pi) / nbins,
                bottom=0.4,  # stack bars vertically
                color=color,
                alpha=alpha,
                edgecolor="black",
                linewidth=0.5,
            )

        ax_phase.set_ylabel("", fontsize=self.fontsize)
        ax_phase.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
        ax_phase.set_xticklabels([f"{d}$^\circ$" for d in np.arange(0, 360, 45)])
        # ax_phase.set_yticks(np.arange(0, 1.1, 0.5))
        ax_phase.set_yticks([])  # Hide radial ticks for cleaner look
        # ax_phase.set_yticklabels([f"{y: .1f}" for y in np.arange(0, 1.1, 0.5)])
        ax_phase.set_ylim(0, 0.66)  # Adjust radial limit for better visualization
        ax_phase.grid(alpha=0.3)

        pos = ax_phase.get_rlabel_position()
        ax_phase.set_rlabel_position(pos + 145)

        lw = 1
        # Magnitude plot (radial / amplitude order)
        ax_mag = fig1.add_subplot(122)

        if spectrum_ordering == "radial":
            ax_mag.plot(
                rad_idx,
                np.abs(spectral_window),
                label=label,
                color="k",
                linestyle="--",
                linewidth=1,
            )
        elif spectrum_ordering == "angular":
            ax_mag.plot(
                rad_idx,
                np.abs(spectral_window)[self.graph.operator.angular_order],
                label=label,
                color="k",
                linestyle="--",
                linewidth=1,
            )

        # markers = ["o", "s", "^"]
        ax_mag.plot(
            rad_idx,
            mag1,
            color="red",
            label="GSO",
            linewidth=lw,
            alpha=0.8,
            linestyle="solid",
            marker=None,
            markersize=markersize,
            markeredgecolor="black",
            markeredgewidth=0.4,
            markevery=5,
        )
        ax_mag.plot(
            rad_idx,
            mag2,
            color="blue",
            label="GS",
            linewidth=lw,
            alpha=0.8,
            linestyle="solid",
            marker=None,
            markersize=markersize,
            markeredgecolor="black",
            markeredgewidth=0.4,
            markevery=5,
        )
        ax_mag.plot(
            rad_idx,
            mag3,
            color="green",
            label="GR",
            linestyle="solid",
            linewidth=lw,
            alpha=0.8,
            marker=None,
            markersize=markersize,
            markeredgecolor="black",
            markeredgewidth=0.4,
            markevery=5,
        )

        # Shade radial lowpass band
        if low_mask is not None:
            true_idx = np.where(low_mask)[0]
            ax_mag.axvspan(
                true_idx.min(),
                true_idx.max(),
                color="gray",
                alpha=0.2,
                # label="Lowband",
            )

        ordering_label = "Modulus" if spectrum_ordering == "radial" else "Argument"
        ax_mag.set_xlabel(
            f"Frequency Index ({ordering_label}) ",
            fontsize=self.fontsize,
            fontname="Helvetica",
        )
        ax_mag.set_ylabel("Magnitude", fontsize=self.fontsize, fontname="Helvetica")
        ax_mag.grid(alpha=0.3)
        ax_mag.legend(fontsize=self.fontsize)

        ax_phase.tick_params(axis="x", which="major", labelsize=self.fontsize, length=3)
        ax_phase.tick_params(axis="y", which="major", labelsize=self.fontsize, length=3)
        ax_mag.tick_params(
            axis="both", which="major", labelsize=self.fontsize, length=3
        )
        ax_mag.set_yticks([0, 0.5, 1])

        for ticklabel in ax_phase.get_xticklabels() + ax_phase.get_yticklabels():
            ticklabel.set_fontname("Helvetica")
        for ticklabel in ax_mag.get_xticklabels() + ax_mag.get_yticklabels():
            ticklabel.set_fontname("Helvetica")

        fig1.subplots_adjust(left=0.07, right=0.98, bottom=0.12, top=0.95, wspace=0.25)
        if not self.verbose:
            plt.close()
        plt.show()

        # Plot graph signals
        if (
            label == "Ideal Shift"
            or label == "Random Shift"
            or label == "Hilbert Shift"
        ):
            initial_signal = self.graph.operator.inverseGFT(
                np.exp(-np.arange(self.graph.N))
            ).real
        else:
            initial_signal = self.graph.operator.inverseGFT(np.ones(self.graph.N)).real

        initial_coefs = self.graph.operator.GFT(initial_signal)
        filtered_ideal = self.graph.operator.inverseGFT(
            spectral_window * initial_coefs
        ).real
        filtered_gso = self.graph.operator.inverseGFT(pred1 * initial_coefs).real
        filtered_gagd = self.graph.operator.inverseGFT(pred2 * initial_coefs).real
        filtered_gqad = self.graph.operator.inverseGFT(pred3 * initial_coefs).real

        spectral_filter = SpectralFilter(self.graph)
        filtered_spectral = spectral_filter.apply(
            initial_signal, self.graph.operator.heat_kernel(0.5)
        ).real

        fig2 = self.plot_temperatures(
            [
                initial_signal[:, None],
                filtered_ideal[:, None],
                filtered_gso[:, None],
                filtered_gagd[:, None],
                filtered_gqad[:, None],
                filtered_spectral[:, None],
            ],
            0,
            self.graph.pos,
            vmin=filtered_ideal.min(),
            vmax=filtered_ideal.max(),
            labels=[
                "Initial Signal",
                label,
                "GSO",
                "GS",
                "GR",
                "Heat Kernel",
            ],
        )

        return fig1, fig2

    def plot_temperatures(
        self, sigs, index, positions, vmin=None, vmax=None, labels=None
    ):
        ncol = len(sigs) // 2
        fig, ax = plt.subplots(
            2,
            ncol,
            figsize=(10, 2.636),
            subplot_kw={"projection": ccrs.PlateCarree()},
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
                ax[n, c].scatter(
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
                    ax[n, c].set_title(labels[i], fontsize=self.fontsize - 2)

                ax[n, c].coastlines(resolution="10m", linewidth=1)
                ax[n, c].add_feature(cfeature.BORDERS.with_scale("10m"))

                # Show only the area we defined
                ax[n, c].set_extent(self.extent)

        fig.tight_layout()
        if not self.verbose:
            plt.close()
        plt.show()

        return fig


if __name__ == "__main__":
    run()
