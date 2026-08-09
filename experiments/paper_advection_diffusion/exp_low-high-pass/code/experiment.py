"""
Experiment: Low-High Pass Advection-Diffusion Filtering on Vortex Torus Graph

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
    from gyraph.utils import (
        load_json,
        configure_experiment_logging,
        set_library_log_levels,
    )

    # Set up logging
    logger = configure_experiment_logging(
        experiment_name="low-high-pass",
        verbose=verbose,
        log_file=None
        if not save_results
        else os.path.join(RESULTS_DIR, "low-high-pass.log"),
        results_dir=RESULTS_DIR if save_results else None,
    )

    # Suppress noisy libraries
    if not verbose:
        set_library_log_levels("ERROR")

    logger.info("=" * 60)
    logger.info(
        "Experiment: Low-High Pass Advection-Diffusion Filtering on Vortex Torus Graph"
    )
    logger.info("=" * 60)

    # Configuration
    config = load_json(os.path.join(EXPERIMENT_DIR, "config", "config.json"))

    logger.info(f"\nConfiguration: {config}")

    experiment = Experiments(
        config=config, verbose=verbose, logger=logger, recompute=recompute
    )
    fig, (figsbis1, figsbis2) = experiment.run_experiment1()

    experiment.run_experiment2()

    results = {
        "config": config,
        "timestamp": datetime.now().isoformat(),
    }

    if save_results:
        from experiments.logging_utils import save_figures

        save_figures(
            figures=[fig, figsbis1, figsbis2],
            filenames=[
                "vortex_filtered_all.png",
                "vortex_filtered_all_spectrum_angular.png",
                "vortex_filtered_all_spectrum_radial.png",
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
        import networkx as nx

        # Import Gyraph components
        from gyraph.graphs import Graph
        from gyraph.graphs.physical_graphs import (
            create_torus_vortex_graph,
            create_inverted_parabola_grid,
            create_mesh_graph,
            create_vortex_graph_surface,
        )
        from gyraph.utils import (
            save,
            load,
        )

        self.config = config
        self.verbose = verbose
        self.logger = logger
        self.recompute = recompute
        self.fontsize = 8

        # Graph 1: Vortex Torus Graph
        G, pos = create_torus_vortex_graph(
            length=config["length"], radius=config["radius"]
        )
        self.graph1 = Graph(G=G, pos=pos)
        self.graph1.set_operator("advection_diffusion", normalize="left")

        # Graph 2: 3D Surface with Vortex Edges
        if os.path.exists(os.path.join(DATA_DIR, "parabola_graph.pkl")):
            self.logger.info(f"Loading precomputed data from {DATA_DIR}...")
            # Load precomputed data if available
            self.graph_obj = load(os.path.join(DATA_DIR, "parabola_graph.pkl"))
            self.graph2 = self.graph_obj["graph"]
            self.surface_type = "inverted_parabola"
        else:
            positions_3d, positions_2d, X, Y, Z = create_inverted_parabola_grid(
                grid_size=config["grid_size"],
                parabola_scale=config["parabola_scale"],
                curve_scale=config["curve_scale"],
            )
            G, vortex_edges, cross_vectors = create_vortex_graph_surface(
                positions_3d,
                positions_2d,
                config["grid_size"],
                config["vortex_radius"],
                config["max_distance"],
            )
            self.surface_type = "inverted_parabola"

            G_mesh = create_mesh_graph(positions_3d, positions_2d, config["grid_size"])

            directed_array = nx.to_numpy_array(G)
            support_array = nx.to_numpy_array(G_mesh)

            # Combine mesh and vortex edges
            lbd = 0.5
            adj_matrix = lbd * directed_array + (1 - lbd) * support_array

            self.graph2 = Graph(adj_matrix=adj_matrix)
            self.graph2.set_operator(name="advection_diffusion")
            self.graph_obj = {
                "graph": self.graph2,
                "G": G,
                "adj_matrix": adj_matrix,
                "vortex_edges": vortex_edges,
                "cross_vectors": cross_vectors,
                "pos_3d": positions_3d,
                "pos_2d": positions_2d,
                "X": X,
                "Y": Y,
                "Z": Z,
                "N": len(positions_3d),
                "config": self.config,
            }
            save(os.path.join(DATA_DIR, "parabola_graph.pkl"), self.graph_obj)

    def run_experiment1(self):
        # Import necessary libraries
        import matplotlib.pyplot as plt

        np.random.seed(99)

        gft_noise = np.ones(self.graph1.N)
        noise_image = self.graph1.operator.inverseGFT(gft_noise)

        low_pass_angle = np.exp(-self.config["exponent"] * np.arange(self.graph1.N))[
            np.argsort(self.graph1.operator.angular_order)
        ]
        low_pass_amp = np.exp(-self.config["exponent"] * np.arange(self.graph1.N))
        high_pass_angle = 1 - low_pass_angle
        high_pass_amp = 1 - low_pass_amp

        # What if we decide when angularly filter, we keep intact purely real components?
        low_pass_angle_real = low_pass_angle.copy()
        low_pass_angle_real[~self.graph1.operator.imaginaries] = 0.05

        noise_filtered_LP_angle = self.graph1.operator.inverseGFT(
            gft_noise * low_pass_angle
        )
        noise_filtered_LP_amp = self.graph1.operator.inverseGFT(
            gft_noise * low_pass_amp
        )
        noise_filtered_HP_angle = self.graph1.operator.inverseGFT(
            gft_noise * high_pass_angle
        )
        noise_filtered_HP_amp = self.graph1.operator.inverseGFT(
            gft_noise * high_pass_amp
        )
        noise_filtered_LP_angle_real = self.graph1.operator.inverseGFT(
            gft_noise * low_pass_angle_real
        )

        filtered = [
            noise_image,
            noise_filtered_LP_angle,
            noise_filtered_LP_amp,
            noise_filtered_HP_angle,
            noise_filtered_HP_amp,
            noise_filtered_LP_angle_real,
        ]

        labels = [
            r"${\bf w}$",
            r"${\bf x}_{\rm low}^{\uparrow}$",
            r"${\bf x}_{\rm low}^{\circ}$",
            r"${\bf x}_{\rm high}^{\uparrow}$",
            r"${\bf x}_{\rm high}^{\circ}$",
            r"${\bf x}_{\rm low}^{\uparrow} (Real)$",
        ]
        colors = ["black", "purple", "deeppink", "orange", "teal", "magenta"]

        fig, ax = plt.subplots(1, 6, figsize=(12, 2))
        for k in range(len(filtered)):
            ax[k].imshow(
                filtered[k].real.reshape(
                    int(self.config["length"]),
                    int(self.config["length"]),
                ),
                cmap="gray",
            )

            for spine in ax[k].spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(colors[k])  # border color
                spine.set_linewidth(1.5)  # border thickness

            ax[k].set_xticks([])
            ax[k].set_yticks([])
            ax[k].set_xlabel(labels[k], fontsize=self.fontsize)
        ax[k].set_xlabel(labels[k], fontsize=self.fontsize - 2, fontname="Helvetica")
        for tick in ax[k].get_xticklabels() + ax[k].get_yticklabels():
            tick.set_fontname("Helvetica")
        fig.tight_layout()

        if not self.verbose:
            plt.close()
        plt.show()

        # sets = [
        #     [
        #         noise_image / np.linalg.norm(noise_image),
        #         noise_filtered_LP_angle / np.linalg.norm(noise_filtered_LP_angle),
        #         noise_filtered_HP_angle / np.linalg.norm(noise_filtered_HP_angle),
        #     ],
        #     [
        #         noise_image / np.linalg.norm(noise_image),
        #         noise_filtered_LP_amp / np.linalg.norm(noise_filtered_LP_amp),
        #         noise_filtered_HP_amp / np.linalg.norm(noise_filtered_HP_amp),
        #     ],
        # ]

        sets = [
            [
                noise_image,
                noise_filtered_LP_angle,
                noise_filtered_HP_angle,
                noise_filtered_LP_amp,
                noise_filtered_HP_amp,
            ],
            [
                noise_image,
                noise_filtered_LP_amp,
                noise_filtered_HP_amp,
                noise_filtered_LP_angle,
                noise_filtered_HP_angle,
            ],
        ]

        figsbis = []
        markers = [["o", "s", "^", "d", "v"], ["o", "d", "v", "s", "^"]]
        markers = [[None] * 5, [None] * 5]  # Disable markers for a cleaner look
        colors = [
            ["black", "purple", "orange", "deeppink", "teal"],
            ["black", "deeppink", "teal", "purple", "orange"],
        ]
        labels_index = [
            [
                r"{\bf w}",
                r"{\bf x}_{\rm low}^{\uparrow}",
                r"{\bf x}_{\rm high}^{\uparrow}",
                r"{\bf x}_{\rm low}^{\circ}",
                r"{\bf x}_{\rm high}^{\circ}",
            ],
            [
                r"{\bf w}",
                r"{\bf x}_{\rm low}^{\circ}",
                r"{\bf x}_{\rm high}^{\circ}",
                r"{\bf x}_{\rm low}^{\uparrow}",
                r"{\bf x}_{\rm high}^{\uparrow}",
            ],
        ]
        for k in range(len(sets)):
            figbis, ax = plt.subplots(1, 1, figsize=(4, 2.5))
            for i in range(len(sets[k])):
                coefs = [
                    np.abs(self.graph1.operator.GFT(sets[k][i]))
                    for i in range(len(sets[k]))
                ]
                radial_smoothness = np.round(
                    self.graph1.operator.radial_smoothness(
                        sets[k][i] / np.linalg.norm(sets[k][i])
                    ),
                    2,
                )
                angular_smoothness = np.round(
                    self.graph1.operator.angular_smoothness(
                        sets[k][i] / np.linalg.norm(sets[k][i])
                    ),
                    2,
                )

                if k == 0:
                    display = coefs[i][self.graph1.operator.angular_order]
                    label = (
                        rf"$S^{{\uparrow}}({labels_index[k][i]})={angular_smoothness}$"
                    )
                else:
                    display = coefs[i]
                    label = rf"$S^{{\circ}}({labels_index[k][i]})={radial_smoothness}$"
                ax.plot(
                    display,
                    label=label if i <= 2 else None,
                    alpha=0.8 if ((i <= 2) and (i > -1)) else 0.2,
                    linewidth=1.5,
                    linestyle="solid"
                    if (k == 0 and i > 2) or (k == 1 and i <= 2 and i > 0)
                    else "dashed",
                    color=colors[k][i],
                    marker=markers[k][i],
                    markeredgecolor="black",
                    markersize=3,
                    markeredgewidth=0.5,
                )

            ax.legend(
                prop={"size": 10.0, "family": "Helvetica"},
                ncols=1,
                # loc=(0.4, 0.33),
                loc="center right",
            )
            ax.tick_params(axis="both", which="major", labelsize=self.fontsize)
            for ticklabel in ax.get_xticklabels() + ax.get_yticklabels():
                ticklabel.set_fontname("Helvetica")
            ax.set_ylabel("Magnitude", fontsize=self.fontsize, fontname="Helvetica")

            ax.set_xscale("log")
            ax.grid(True, which="major", linestyle="--", linewidth=0.5)
            if not self.verbose:
                plt.close()
            plt.show()
            figsbis.append(figbis)

        return fig, figsbis

    def run_experiment2(self):
        import matplotlib.pyplot as plt
        from gyraph.utils.plot_mesh import plot_signal_on_regular_surface

        np.random.seed(0)
        noise_image = np.random.multivariate_normal(
            np.zeros(self.graph2.N), np.eye(self.graph2.N)
        )

        gft_noise = self.graph2.operator.GFT(noise_image)
        low_pass_angle = np.exp(-self.config["exponent"] * np.arange(self.graph2.N))[
            np.argsort(self.graph2.operator.angular_order)
        ]
        low_pass_amp = np.exp(-self.config["exponent"] * np.arange(self.graph2.N))

        noise_filtered_LP_angle = self.graph2.operator.inverseGFT(
            gft_noise * low_pass_angle
        )
        noise_filtered_LP_amp = self.graph2.operator.inverseGFT(
            gft_noise * low_pass_amp
        )

        filtered = [
            noise_image.real.reshape(-1),
            noise_filtered_LP_angle.real.reshape(-1),
            noise_filtered_LP_amp.real.reshape(-1),
        ]

        fig = plot_signal_on_regular_surface(
            X=self.graph_obj["X"],
            Y=self.graph_obj["Y"],
            Z=self.graph_obj["Z"],
            grid_size=int(np.sqrt(self.graph_obj["N"])),
            upsample=self.config["upsample_factor"],
            sigs=filtered,
            surface_type=self.surface_type,
            curve_scale=self.config["curve_scale"],
            parabola_scale=self.config["parabola_scale"],
            bump_scale=self.config["bump_scale"],
            labels=["Noise", "Angular-LP", "Radial-LP"],
        )

        if not self.verbose:
            plt.close(fig)

        return fig


if __name__ == "__main__":
    run()
