"""
Experiment: Frequency Ordering Advection-Diffusion Vortex

This experiment demonstrates the use of advection-diffusion operators
for signal processing on directed graphs.
"""

import os
import json
from datetime import datetime

import numpy as np

# Get the directory of this script for relative paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(EXPERIMENT_DIR, "data")
RESULTS_DIR = os.path.join(EXPERIMENT_DIR, "results")


def run(
    save_results: bool = True, verbose: bool = True, recompute: bool = False
) -> dict:
    """
    Run the basic advection-diffusion filtering experiment.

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
    # Import Gyraph components
    from gyraph.utils import (
        load_json,
        configure_experiment_logging,
        set_library_log_levels,
    )

    # Set up logging
    logger = configure_experiment_logging(
        experiment_name="frequency_ordering_vortex",
        verbose=verbose,
        log_file=None
        if not save_results
        else os.path.join(RESULTS_DIR, "frequency_ordering_vortex.log"),
        results_dir=RESULTS_DIR if save_results else None,
    )

    # Suppress noisy libraries
    if not verbose:
        set_library_log_levels("ERROR")

    logger.info("=" * 60)
    logger.info("Experiment: Frequency Ordering Advection-Diffusion Vortex")
    logger.info("=" * 60)

    # Configuration
    config = load_json(os.path.join(EXPERIMENT_DIR, "config", "config.json"))

    logger.info(f"\nConfiguration: {config}")

    experiment = Experiments(
        config=config, verbose=verbose, logger=logger, recompute=recompute
    )

    fig1 = experiment.run_experiment1()
    fig2 = experiment.run_experiment2()
    fig3 = experiment.run_experiment3()
    fig4 = experiment.run_experiment4()

    results = {
        "config": config,
        "timestamp": datetime.now().isoformat(),
    }

    if save_results:
        from experiments.logging_utils import save_figures

        save_figures(
            figures=[fig1, fig2, fig3, fig4],
            filenames=[
                "smoothness_vs_angle_amplitude.png",
                "smoothness_ordered.png",
                "smoothness_ordered-images.png",
                "spectra_distribution.png",
            ],
            results_dir=RESULTS_DIR,
            logger=logger,
            dpi=300,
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
        # Import necessary libraries
        from tqdm import tqdm

        # Import Gyraph components
        from gyraph.graphs import Graph
        from gyraph.graphs.physical_graphs import create_torus_vortex_graph
        from gyraph.utils import directed_variation, TV, load, save

        self.config = config
        self.verbose = verbose
        self.logger = logger
        self.recompute = recompute
        self.fontsize = 8

        G, pos = create_torus_vortex_graph(
            length=config["length"], radius=config["radius"]
        )
        if os.path.exists(os.path.join(DATA_DIR, "operator.pkl")) and not recompute:
            self.graph = load(os.path.join(DATA_DIR, "operator.pkl"))
        else:
            self.graph = Graph(G=G, pos=pos)
            self.graph.set_operator("advection_diffusion", normalize="left")
            save(os.path.join(DATA_DIR, "operator.pkl"), self.graph)

        if os.path.exists(os.path.join(DATA_DIR, "metrics.pkl")) and not recompute:
            self.dv_values, self.tvg_values, self.real_values, self.imag_values = load(
                os.path.join(DATA_DIR, "metrics.pkl")
            )
            if (
                self.dv_values.shape[0] != self.graph.N
            ):  # In case the graph size changed
                os.remove(os.path.join(DATA_DIR, "metrics.pkl"))
        if not os.path.exists(os.path.join(DATA_DIR, "metrics.pkl")):
            os.makedirs(DATA_DIR, exist_ok=True)
            self.dv_values = np.array(
                [
                    directed_variation(
                        self.graph.operator.U[:, k].real, self.graph.adj_matrix
                    )
                    for k in tqdm(
                        range(self.graph.N),
                        desc="DV",
                        position=0,
                        leave=True,
                        disable=not verbose,
                    )
                ]
            )
            self.tvg_values = np.array(
                [
                    TV(self.graph.operator.U[:, k].real, self.graph.adj_matrix)
                    for k in tqdm(
                        range(self.graph.N),
                        desc="TVG",
                        position=0,
                        leave=True,
                        disable=not verbose,
                    )
                ]
            )
            self.real_values = np.array(
                [self.graph.operator.V[k].real for k in range(self.graph.N)]
            )
            self.imag_values = np.array(
                [np.abs(self.graph.operator.V[k].imag) for k in range(self.graph.N)]
            )
            save(
                os.path.join(DATA_DIR, "metrics.pkl"),
                (self.dv_values, self.tvg_values, self.real_values, self.imag_values),
            )

    def run_experiment1(self):
        # Import necessary libraries
        import matplotlib.pyplot as plt

        # Import Gyraph components
        from gyraph.utils.numericals import standardize

        # Plot 1: Smoothness vs Angle and Amplitude
        fig, ax = plt.subplots(1, 2, figsize=(8, 2), constrained_layout=True)

        transparency = 0.1
        colors = ["red", "blue", "green", "orange"]
        labels = ["DV", "TV", "Real", "Imaginary"]

        for odx, other_smoothness in enumerate(
            [self.dv_values, self.tvg_values, self.real_values, self.imag_values]
        ):
            ax[0].scatter(
                -self.graph.operator.angular_frequencies[
                    self.graph.operator.imaginaries
                ],
                standardize(other_smoothness[self.graph.operator.imaginaries]),
                color=colors[odx],
                s=10,
                alpha=transparency,
                edgecolors="black",
                linewidth=0.5,
            )
            # ax[0].set_title('Versus Angles', fontsize=14)
            ax[0].set_xticks(-np.linspace(0, 1, 3), np.round(np.linspace(0, 1, 3), 3))
            ax[0].set_xlabel("Angle", fontsize=self.fontsize)
            ax[0].tick_params(axis="both", which="major", labelsize=self.fontsize)
            ax[0].grid(True)
            # To have full color in legend
            ax[0].scatter([], [], color=colors[odx], label=labels[odx], s=50)

            # Plot of amplitude ordered
            ax[1].scatter(
                self.graph.operator.radial_frequencies,
                standardize(other_smoothness),
                color=colors[odx],
                label=labels[odx],
                s=10,
                alpha=transparency,
                edgecolors="black",
                linewidth=0.5,
            )
            # ax[1].set_title('Versus Amplitude', fontsize=14)
            ax[1].set_xlabel("Amplitude", fontsize=self.fontsize)
            ax[1].tick_params(axis="both", which="major", labelsize=self.fontsize)
            ax[1].grid(True)

        ax[0].legend(fontsize=self.fontsize)
        if not self.verbose:
            plt.close()
        plt.show()

        return fig

    def run_experiment2(self):
        # Import necessary libraries
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(16, 2), constrained_layout=True)

        colors = ["red", "blue", "green", "orange"]
        labels = ["DV", "TV", "Real", "Imaginary"]

        nr, nc = 2, 6
        gs = fig.add_gridspec(nr, nc)
        ax1 = fig.add_subplot(gs[:, : nc // 2])
        ax2 = fig.add_subplot(gs[:, nc // 2 :])

        transparency = 0.2
        cutoff_display = np.sum(self.graph.operator.imaginaries)
        im_only_angle_order = np.argsort(
            self.graph.operator.angular_frequencies[self.graph.operator.imaginaries]
        )[::-1]

        plw = 0.1
        lw = 4
        psize = 20
        for odx, other_smoothness in enumerate(
            [self.dv_values, self.tvg_values, self.real_values, self.imag_values]
        ):
            matched_order = np.argsort(
                other_smoothness[self.graph.operator.imaginaries][im_only_angle_order]
            )[:cutoff_display]
            ax1.scatter(
                np.arange(self.graph.N)[:cutoff_display],
                matched_order,
                psize,
                color=colors[odx],
                alpha=transparency,
                linewidth=plw,
                edgecolors="black",
            )
            # To have full color in legend
            ax1.scatter(
                [],
                [],
                color=colors[odx],
                label=labels[odx],
                s=25,
                edgecolors="black",
                linewidth=0.5,
            )
            ax1.tick_params(axis="both", which="major", labelsize=self.fontsize)

            # Plot of amplitude ordered
            matched_order = np.argsort(other_smoothness)[:cutoff_display]
            ax2.scatter(
                np.arange(self.graph.N)[:cutoff_display],
                matched_order,
                psize,
                color=colors[odx],
                label=labels[odx],
                alpha=transparency,
                linewidth=plw,
                edgecolors="black",
            )
            ax2.tick_params(axis="both", which="major", labelsize=self.fontsize)

        ax1.plot(
            np.arange(cutoff_display),
            label="1-1",
            linewidth=lw,
            color="black",
            linestyle="--",
            alpha=1,
        )
        ax2.plot(
            np.arange(cutoff_display),
            label="1-1",
            linewidth=lw,
            color="black",
            linestyle="--",
            alpha=1,
        )
        ax1.set_ylabel("Argument", fontsize=self.fontsize)
        ax2.set_ylabel("Modulus", fontsize=self.fontsize)
        ax1.grid(True)
        ax2.grid(True)

        # Add an overarching legend for both plots
        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            fontsize=self.fontsize,
            ncol=5,
            bbox_to_anchor=(0.52, 1.25),
        )
        if not self.verbose:
            plt.close()
        plt.show()

        return fig

    def run_experiment3(self):
        # Import necessary libraries
        import matplotlib.pyplot as plt

        # Plot 3: Smoothness ordered images
        vmin, vmax = -0.025, 0.025
        labels = ["Real", "Imaginary", "Directed \nVariation", "Total \nVariation"]
        fig = plt.figure(figsize=(6, 3), constrained_layout=True)

        nr, nc = 3, 6
        gs = fig.add_gridspec(nr, nc)

        ax_sample1 = [fig.add_subplot(gs[k, 1]) for k in range(3)]
        ax_sample2 = [fig.add_subplot(gs[k, 0]) for k in range(3)]

        ax_images_ang = [
            [fig.add_subplot(gs[k, 2 + n]) for k in range(3)] for n in range(nc - 2)
        ]

        cmap = plt.get_cmap("gray")
        im_only_angle_order = np.argsort(
            self.graph.operator.angular_frequencies[self.graph.operator.imaginaries]
        )[::-1]

        # Global variables used
        def get_image(U, idx, angle_flag=True):
            size = int(np.sqrt(U.shape[0]))
            if angle_flag:
                return U[:, self.graph.operator.imaginaries][:, im_only_angle_order][
                    :, idx
                ].real.reshape(size, size)
            else:
                return U[:, idx].real.reshape(size, size)

        poi_a = [0, 20, 50]
        poi_d = [1, 20, 50]
        for odx, other_smoothness in enumerate(
            [self.real_values, self.imag_values, self.dv_values, self.tvg_values]
        ):
            if odx == 1:
                smoothness_order = np.argsort(other_smoothness)[::-1]
            else:
                smoothness_order = np.argsort(other_smoothness)

            for ridx in range(nr):
                ax_images_ang[odx][ridx].imshow(
                    get_image(
                        self.graph.operator.U,
                        smoothness_order[poi_d[ridx]],
                        angle_flag=False,
                    ),
                    vmin=vmin,
                    vmax=vmax,
                    cmap=cmap,
                )
                ax_images_ang[odx][ridx].set_xticks([])
                ax_images_ang[odx][ridx].set_yticks([])
            ax_images_ang[odx][0].set_title(f"{labels[odx]}", fontsize=self.fontsize)

        for ridx in range(3):
            ax_sample1[ridx].imshow(
                get_image(self.graph.operator.U, poi_a[ridx]),
                vmin=vmin,
                vmax=vmax,
                cmap=cmap,
            )
            ax_sample1[ridx].set_xticks([])
            ax_sample1[ridx].set_yticks([])
            ax_sample1[ridx].set_title("")

        ax_sample1[0].set_title("Argument", fontsize=self.fontsize)

        for ridx in range(3):
            ax_sample2[ridx].imshow(
                get_image(self.graph.operator.U, poi_d[ridx], angle_flag=False),
                vmin=vmin,
                vmax=vmax,
                cmap=cmap,
            )
            ax_sample2[ridx].set_xticks([])
            ax_sample2[ridx].set_yticks([])
            ax_sample2[ridx].set_title("")
            ax_sample2[ridx].set_ylabel(
                rf"$N={poi_d[ridx]}$", fontsize=self.fontsize + 2
            )
        ax_sample2[0].set_title("Modulus", fontsize=self.fontsize)

        plt.tight_layout()
        if not self.verbose:
            plt.close()
        plt.show()

        return fig

    def run_experiment4(self):
        # Import necessary libraries
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, figsize=(4.5, 3))

        alphas = (
            self.graph.N
            - self.graph.operator.radial_order
            + self.graph.N
            - self.graph.operator.angular_order
        ) / (2 * self.graph.N)
        convex_ratio = (
            self.graph.N
            - self.graph.operator.radial_order
            + self.graph.operator.angular_order
        ) / 2
        colors = plt.cm.cool(convex_ratio / self.graph.N)
        ax.scatter(
            self.graph.operator.V.real,
            self.graph.operator.V.imag,
            color=colors,
            s=10,
            edgecolors="black",
            linewidth=0.2,
            alpha=alphas,
        )
        ax.set_xlabel("Real Part", fontsize=self.fontsize + 2)
        ax.set_ylabel("Imaginary Part", fontsize=self.fontsize + 2)
        ax.tick_params(axis="both", which="major", labelsize=self.fontsize + 2)
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)

        norm = plt.Normalize(
            vmin=(convex_ratio / self.graph.N).min(),
            vmax=(convex_ratio / self.graph.N).max(),
        )
        sm = plt.cm.ScalarMappable(cmap=plt.cm.cool, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax)
        cbar.set_label("", fontsize=self.fontsize)
        cbar.ax.tick_params(labelsize=self.fontsize + 2)

        if not self.verbose:
            plt.close()
        plt.show()

        return fig


if __name__ == "__main__":
    run()
