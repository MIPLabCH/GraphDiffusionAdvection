"""
Experiment: Basic Advection-Diffusion Filtering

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
        experiment_name="dilation-shift-cycle",
        verbose=verbose,
        log_file=None
        if not save_results
        else os.path.join(RESULTS_DIR, "dilation-shift-cycle.log"),
        results_dir=RESULTS_DIR if save_results else None,
    )

    # Suppress noisy libraries
    if not verbose:
        set_library_log_levels("ERROR")

    logger.info("=" * 60)
    logger.info("Experiment: Advection-Diffusion Cycle Graph")
    logger.info("=" * 60)

    # Configuration
    config = load_json(os.path.join(EXPERIMENT_DIR, "config", "config.json"))

    logger.info(f"\nConfiguration: {config}")

    experiment = Experiments(
        config=config, verbose=verbose, logger=logger, recompute=recompute
    )
    fig1, fig2, fig3, fig4 = experiment.run_experiment1()

    results = {
        "config": config,
        "timestamp": datetime.now().isoformat(),
    }

    # Step 5: Save results
    if save_results:
        from experiments.logging_utils import save_figures

        save_figures(
            figures=[fig1, fig2, fig3, fig4],
            filenames=[
                "1d-advection.png",
                "1d-diffusion.png",
                "1d-advection_on_cycle.png",
                "1d-diffusion_on_cycle.png",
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
        self.config = config
        self.verbose = verbose
        self.logger = logger
        self.recompute = recompute

    def run_experiment1(self):
        # Import necessary libraries
        import matplotlib.pyplot as plt

        # Import Gyraph components
        from gyraph.graphs import Graph
        from gyraph.graphs.basic_graphs import create_cycle_graph

        # Step 1: Create a cycle graph
        n = self.config["n_nodes"]
        dc = self.config["diffusion_coefficient"]
        ac = self.config["advection_coefficient"]
        G, pos = create_cycle_graph(n, 1)
        graph = Graph(G=G, pos=pos)
        graph.set_operator("advection_diffusion")

        # Step 2: Define Transport and Heat Kernel
        advect_diffuse_kernel = graph.operator.heat_transport_kernel(dc, ac)
        advect_kernel = graph.operator.transport_kernel(ac)
        diffuse_kernel = graph.operator.heat_kernel(dc)

        # Step 3: Generate signals and apply filtering
        x = np.exp(-2 * (np.linspace(-3, 3, graph.N) ** 2))  # Starting Gaussian signal
        xhat = graph.operator.GFT(x)
        xhats_filtered = [[xhat] for _ in range(3)]  # For AD, D, A
        num_steps = 5000
        for _ in range(num_steps):
            xhats_filtered[0].append(xhats_filtered[0][-1] * advect_diffuse_kernel)
            xhats_filtered[1].append(xhats_filtered[1][-1] * advect_kernel)
            xhats_filtered[2].append(xhats_filtered[2][-1] * diffuse_kernel)

        pde_simulation = np.array(
            [
                [
                    graph.operator.inverseGFT(xhats_filtered[sidx][k])
                    / np.linalg.norm(graph.operator.inverseGFT(xhats_filtered[sidx][k]))
                    * np.linalg.norm(x)
                    for k in range(num_steps)
                ]
                for sidx in range(3)
            ]
        )

        # Rotate node positions by 90 degrees counterclockwise
        pos = {u: (y, -x) for u, (x, y) in pos.items()}

        node_size = 50
        fig_sig1, ax_sig = plt.subplots(1, 2, figsize=(4, 2))
        signals = [pde_simulation[1][0].real, pde_simulation[1][250].real]
        colors = ["Greys", "Reds"]
        for k in range(2):
            vmin, vmax = (
                signals[k].min(),
                signals[k].max() * 1.1,
            )  # Add some padding to vmax for better color contrast
            for u, v in G.edges():
                ax_sig[k].plot(
                    [pos[u][0], pos[v][0]],
                    [pos[u][1], pos[v][1]],
                    color="lightgray",
                    linewidth=1.5,
                    zorder=1,
                )
            ax_sig[k].scatter(
                [pos[i][0] for i in range(0, n, 2)],
                [pos[i][1] for i in range(0, n, 2)],
                c=signals[k][::2],
                cmap=colors[k],
                s=node_size,
                edgecolors="k",
                linewidths=0.8,
                vmin=vmin,
                vmax=vmax,
                zorder=2,
            )
            ax_sig[k].set_axis_off()
        fig_sig1.tight_layout()
        if not self.verbose:
            plt.close(fig_sig1)
        plt.show()

        fig_sig2, ax_sig = plt.subplots(1, 2, figsize=(4, 2))
        signals = [pde_simulation[2][0].real, pde_simulation[2][1000].real]
        colors = ["Greys", "Reds"]
        for k in range(2):
            vmin, vmax = (
                signals[k].min(),
                signals[k].max() * 1.1,
            )  # Add some padding to vmax for better color contrast
            for u, v in G.edges():
                ax_sig[k].plot(
                    [pos[u][0], pos[v][0]],
                    [pos[u][1], pos[v][1]],
                    color="lightgray",
                    linewidth=1.5,
                    zorder=1,
                )
            ax_sig[k].scatter(
                [pos[i][0] for i in range(0, n, 2)],
                [pos[i][1] for i in range(0, n, 2)],
                c=signals[k][::2],
                cmap=colors[k],
                s=node_size,
                edgecolors="k",
                linewidths=0.8,
                vmin=vmin,
                vmax=vmax,
                zorder=2,
            )
            ax_sig[k].set_axis_off()
        fig_sig2.tight_layout()
        if not self.verbose:
            plt.close(fig_sig2)
        plt.show()

        # Step 4: Plot results
        # Plot 1
        fig1, ax = plt.subplots(1, figsize=(4, 2))
        ax.plot(
            pde_simulation[1][100].real, linestyle="solid", linewidth=2, label="initial"
        )
        ax.plot(
            pde_simulation[1][850].real,
            linewidth=2,
            label="filtered",
            linestyle="solid",
        )
        ax.legend(prop={"family": "Helvetica", "size": 12}, loc=(0.75, 0.6))
        ax.set_ylim(-0.1, 1.5)
        # Add an arrow above the plots
        ax.annotate(
            r"$g^\uparrow({{\bf L}})$",
            xy=(0.6, 0.85),
            xytext=(0.47, 0.82),
            xycoords="axes fraction",
            textcoords="axes fraction",
            fontsize=12,
        )

        ax.annotate(
            "",
            xy=(0.64, 0.75),
            xytext=(0.43, 0.75),
            xycoords="axes fraction",
            textcoords="axes fraction",
            arrowprops=dict(arrowstyle="->", lw=2.0),
        )
        ax.set_yticks([])
        ax.set_xticks([])
        ax.axis("off")
        if not self.verbose:
            plt.close()
        plt.show()

        # Plot 2
        fig2, ax = plt.subplots(1, figsize=(4, 2))
        ax.plot(
            pde_simulation[2][0].real, linestyle="solid", linewidth=2, label="initial"
        )
        ax.plot(
            pde_simulation[2][1000].real,
            linestyle="solid",
            linewidth=2,
            label="filtered",
        )
        ax.legend(prop={"family": "Helvetica", "size": 12}, loc=(0.7, 0.6))
        ax.set_ylim(-0.1, 1.15)
        ax.annotate(
            r"$g^\circ({{\bf L}})$",
            xy=(0.12, 0.55),
            xytext=(0.12, 0.55),
            xycoords="axes fraction",
            textcoords="axes fraction",
            fontsize=12,
        )

        ax.annotate(
            "",
            xy=(0.1, 0.3),
            xytext=(0.1, 0.75),
            xycoords="axes fraction",
            textcoords="axes fraction",
            arrowprops=dict(arrowstyle="->", lw=2.0),
        )

        ax.set_yticks([])
        ax.set_xticks([])
        ax.axis("off")
        if not self.verbose:
            plt.close()
        plt.show()

        return fig1, fig2, fig_sig1, fig_sig2


if __name__ == "__main__":
    run()
