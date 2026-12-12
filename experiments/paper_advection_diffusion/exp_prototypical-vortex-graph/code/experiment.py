"""
Experiment: Creating Prototypical Vortex Graph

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

# One colour per kind of thing, so both figures stay consistent.
INK = "#2B2B2B"  # nodes carrying the vortex
PALE = "#DCDCDC"  # nodes outside it
GRID = "#D7D7D7"  # undirected grid edges
WRAP = "#7FA6C9"  # periodic (wrap-around) neighbours
FLOW = "#C2453F"  # directed vortex edges and flow arrows
REGION_FILL, REGION_EDGE = "#FBF3F2", "#C9A7A4"  # the disc the vortex lives in

FIGURE_STYLE = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 8,
    "legend.fontsize": 7,
}

# Both figures use the same canvas and the same margin around the grid, and
# they are saved without the usual crop-to-content. The two files therefore
# come out at exactly the same number of pixels, and the grid is drawn at the
# same scale in both, so a pair of \includegraphics with the same width lines
# up in LaTeX.
FIGURE_SIZE = (3.9, 3.9)
FIGURE_MARGIN = 1.5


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
        experiment_name="prototypical_vortex_graph",
        verbose=verbose,
        log_file=None
        if not save_results
        else os.path.join(RESULTS_DIR, "prototypical_vortex_graph.log"),
        results_dir=RESULTS_DIR if save_results else None,
    )

    # Suppress noisy libraries
    if not verbose:
        set_library_log_levels("ERROR")

    logger.info("=" * 60)
    logger.info("Experiment: Creating Prototypical Vortex Graph")
    logger.info("=" * 60)

    # Configuration
    config = load_json(os.path.join(EXPERIMENT_DIR, "config", "config.json"))

    logger.info(f"\nConfiguration: {config}")

    # Run Experiments
    experiment = Experiments(config=config, verbose=verbose, recompute=recompute)
    fig1 = experiment.run_experiment1()
    fig2 = experiment.run_experiment2()

    results = {
        "config": config,
        "timestamp": datetime.now().isoformat(),
    }

    if save_results:
        from experiments.logging_utils import save_figures

        save_figures(
            figures=[fig1, fig2],
            filenames=[
                "vortex_field.png",
                "torus_advection_graph.png",
            ],
            results_dir=RESULTS_DIR,
            logger=logger,
            dpi=300,
            bbox_inches=None,  # keep the canvas, so both files match in size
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

        # Import necessary libraries
        import networkx as nx

        # Import Gyraph components
        from gyraph.graphs.physical_graphs import create_torus_graph

        length = self.config["length"]
        radius = self.config["radius"]
        self.G_torus, self.pos_torus = create_torus_graph(length)
        points = np.array(list(self.pos_torus.values()))
        centers = points.mean(axis=0)

        for node_coord in self.pos_torus.keys():
            self.pos_torus[node_coord] = (
                self.pos_torus[node_coord][0] - centers[0],
                self.pos_torus[node_coord][1] - centers[1],
            )

        self.G_torus_directed = nx.DiGraph()

        # Add nodes
        self.G_torus_directed.add_nodes_from(self.G_torus.nodes())

        # Draw additional edges to form a circle
        # Select points that are within a radius then link them
        r1, r2 = 0, radius  # Define the radius for selecting points to form a circle
        center = np.array([0, 0])  # Center of the circle

        # Find nodes within the specified radius
        nodes_within_radius = [
            node
            for node, coord in self.pos_torus.items()
            if (np.linalg.norm(np.array(coord) - center, ord=2) <= r2)
            and (np.linalg.norm(np.array(coord) - center, ord=2) >= (r1))
        ]

        # Create edges between consecutive nodes within the radius
        max_distance = 2  # Define the maximum distance for linking nodes

        self.circle_edges = []
        for i, node1 in enumerate(nodes_within_radius):
            for j, node2 in enumerate(nodes_within_radius):
                if (
                    i != j
                    and np.linalg.norm(
                        np.array(self.pos_torus[node1])
                        - np.array(self.pos_torus[node2]),
                        ord=1,
                    )
                    <= max_distance
                ):
                    c1, c2 = (
                        self.pos_torus[node1][0] + 1j * self.pos_torus[node1][1],
                        self.pos_torus[node2][0] + 1j * self.pos_torus[node2][1],
                    )

                    same_radius = (
                        np.abs(
                            np.linalg.norm(self.pos_torus[node1] - center, ord=2)
                            - np.linalg.norm(self.pos_torus[node2] - center, ord=2)
                        )
                        < 1
                    )
                    angle_diff = np.angle(c2 / c1)

                    if same_radius and (angle_diff < 0):
                        self.circle_edges.append(
                            (node2, node1)
                        )  # Directed edge from node2 to node1

        for edge in self.circle_edges:
            self.G_torus_directed.add_edge(
                edge[0], edge[1], weight=1
            )  # Add a weight and direction attribute

    # ──────────────────────────────────────────────────────────────────
    # Pieces shared by the two figures
    # ──────────────────────────────────────────────────────────────────
    def vortex_edges(self):
        """
        The directed vortex edges that are short enough to draw.

        A handful of the edges built in `__init__` join nodes two steps
        apart; drawn as arrows they would cut across their neighbours, so
        they are left out of the pictures.
        """
        return [
            (u, v)
            for u, v in self.circle_edges
            if np.linalg.norm(np.array(self.pos_torus[v]) - np.array(self.pos_torus[u]))
            < 2
        ]

    def grid_edges(self):
        """
        The undirected grid edges, split into the ordinary ones and the
        periodic ones.

        The grid wraps around, so a handful of its edges join a node on one
        border to its partner on the opposite border. Drawn as straight
        lines they would stretch right across the picture, so the two groups
        are drawn differently.
        """
        ordinary, periodic = [], []
        for u, v in self.G_torus.edges():
            far = (
                np.linalg.norm(
                    np.array(self.pos_torus[u]) - np.array(self.pos_torus[v])
                )
                > 1.5
            )
            (periodic if far else ordinary).append((u, v))
        return ordinary, periodic

    def draw_grid(self, ax):
        """
        The undirected grid, in light grey.

        `linestyle` is given explicitly on purpose: this project loads the
        "ieee" plotting style, whose colour cycle also cycles the line style,
        so a loop of plot calls would otherwise come out solid, dashed,
        dotted, dash-dotted, solid, ... in turn.
        """
        ordinary, _ = self.grid_edges()
        for u, v in ordinary:
            p, q = self.pos_torus[u], self.pos_torus[v]
            ax.plot(
                [p[0], q[0]],
                [p[1], q[1]],
                color=GRID,
                linewidth=0.9,
                linestyle="-",
                zorder=0,
                solid_capstyle="round",
            )

    def draw_periodic_neighbours(self, ax):
        """
        The wrap-around edges, shown where they belong.

        Each border node gets a faint copy of the node it wraps to, one step
        further out, joined by an ordinary edge. The grid visibly carries on
        past the border and comes back round the other side. These edges are
        undirected, so they carry no arrow head.
        """
        _, periodic = self.grid_edges()
        for u, v in periodic:
            for near, far in ((u, v), (v, u)):
                p = np.array(self.pos_torus[near])
                copy = p + np.sign(p - np.array(self.pos_torus[far]))
                ax.plot(
                    [p[0], copy[0]],
                    [p[1], copy[1]],
                    color=WRAP,
                    linewidth=0.9,
                    linestyle="-",
                    alpha=0.75,
                    zorder=0,
                    solid_capstyle="round",
                )
                ax.scatter(
                    copy[0],
                    copy[1],
                    s=13,
                    facecolors="white",
                    edgecolors=WRAP,
                    linewidths=0.9,
                    alpha=0.9,
                    zorder=3,
                )

    def draw_vortex_region(self, ax):
        """The disc the vortex edges were built inside."""
        from matplotlib.patches import Circle

        radius = self.config["radius"] + 0.35
        ax.add_patch(
            Circle((0, 0), radius, facecolor=REGION_FILL, edgecolor="none", zorder=-1)
        )
        ax.add_patch(
            Circle(
                (0, 0),
                radius,
                fill=False,
                edgecolor=REGION_EDGE,
                linestyle=(0, (5, 4)),
                linewidth=0.9,
                zorder=1,
            )
        )

    def draw_nodes(self, ax, vortex_size=26, static_size=11, hollow=True):
        """Nodes inside the vortex, picked out from the ones outside it."""
        coords = np.array([self.pos_torus[n] for n in sorted(self.pos_torus)])
        inside = np.array(
            [
                np.linalg.norm(self.pos_torus[n]) <= self.config["radius"]
                for n in sorted(self.pos_torus)
            ]
        )
        ax.scatter(
            *coords[~inside].T, s=static_size, c=PALE, edgecolors="none", zorder=5
        )
        if hollow:
            ax.scatter(
                *coords[inside].T,
                s=vortex_size,
                c="white",
                edgecolors=INK,
                linewidths=1.1,
                zorder=6,
            )
        else:
            ax.scatter(
                *coords[inside].T, s=vortex_size, c=INK, edgecolors="none", zorder=6
            )

    def square_axes(self, ax, pad=1.0):
        """Equal aspect, no frame, a little room around the grid."""
        coords = np.array(list(self.pos_torus.values()))
        low, high = coords.min(), coords.max()
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(low - pad, high + pad)
        ax.set_ylim(low - pad, high + pad)

    # ──────────────────────────────────────────────────────────────────
    # The figures
    # ──────────────────────────────────────────────────────────────────
    def run_experiment1(self):
        """One flow vector per node, showing the vortex the edges describe."""
        # Import necessary libraries
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle

        # Add up the outgoing vortex edges at each node, then keep only the
        # direction: every arrow is drawn the same length.
        flow = {}
        for u, v in self.vortex_edges():
            step = np.array(self.pos_torus[v]) - np.array(self.pos_torus[u])
            if np.linalg.norm(step) > 0:
                flow[u] = flow.get(u, np.zeros(2)) + step
        flow = {
            u: s / np.linalg.norm(s) for u, s in flow.items() if np.linalg.norm(s) > 0
        }

        start = np.array([self.pos_torus[u] for u in flow])
        direction = np.array([flow[u] for u in flow])

        with plt.rc_context(FIGURE_STYLE):
            fig, ax = plt.subplots(1, figsize=FIGURE_SIZE)

            radius = self.config["radius"]
            ax.add_patch(
                Circle(
                    (0, 0),
                    radius + 0.35,
                    fill=False,
                    edgecolor="#BDBDBD",
                    linestyle=(0, (5, 4)),
                    linewidth=0.8,
                    zorder=1,
                )
            )
            self.draw_nodes(ax, vortex_size=17, static_size=9, hollow=False)
            ax.quiver(
                start[:, 0],
                start[:, 1],
                direction[:, 0],
                direction[:, 1],
                color=FLOW,
                angles="xy",
                scale_units="xy",
                scale=1.3,
                width=0.009,
                headwidth=4.2,
                headlength=5.0,
                headaxislength=4.2,
                zorder=4,
            )

            # ax.legend(
            #     handles=[
            #         Line2D(
            #             [],
            #             [],
            #             marker="o",
            #             ls="",
            #             mfc=INK,
            #             mec="none",
            #             ms=4,
            #             label="Vortex node",
            #         ),
            #         Line2D(
            #             [],
            #             [],
            #             marker="o",
            #             ls="",
            #             color=PALE,
            #             ms=3.2,
            #             label="Static node",
            #         ),
            #         Line2D(
            #             [],
            #             [],
            #             color=FLOW,
            #             linewidth=1.6,
            #             linestyle="-",
            #             label="Flow direction",
            #         ),
            #         Line2D(
            #             [],
            #             [],
            #             color="#BDBDBD",
            #             linewidth=0.8,
            #             linestyle=(0, (5, 4)),
            #             label=rf"$r = {radius}$",
            #         ),
            #     ],
            #     loc="upper center",
            #     bbox_to_anchor=(0.5, 0.02),
            #     ncol=2,
            #     frameon=False,
            #     handletextpad=0.5,
            #     columnspacing=1.3,
            #     labelspacing=0.45,
            # )
            self.square_axes(ax, pad=FIGURE_MARGIN)
            fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

        if not self.verbose:
            plt.close()
        plt.show()

        return fig

    def run_experiment2(self):
        """The graph itself: the grid, how it wraps, and the vortex on top."""
        # Import necessary libraries
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyArrowPatch

        with plt.rc_context(FIGURE_STYLE):
            fig, ax = plt.subplots(1, figsize=FIGURE_SIZE)

            self.draw_grid(ax)
            # self.draw_periodic_neighbours(ax)
            self.draw_vortex_region(ax)

            # The vortex edges. A slight curve tells the two directions of a
            # pair apart and keeps the arrow head off the grey grid line.
            for u, v in self.vortex_edges():
                ax.add_patch(
                    FancyArrowPatch(
                        self.pos_torus[u],
                        self.pos_torus[v],
                        arrowstyle="-|>",
                        mutation_scale=8,
                        connectionstyle="arc3,rad=0.17",
                        color=FLOW,
                        linewidth=1.15,
                        linestyle="-",
                        alpha=0.92,
                        shrinkA=4.5,
                        shrinkB=4.5,
                        zorder=4,
                    )
                )
            self.draw_nodes(ax)

            # ax.text(
            #     0.5, -0.075,
            #     "Where a vortex edge coincides with a grid edge,\nthe two weights add.",
            #     transform=ax.transAxes, ha="center", va="top", fontsize=6.8,
            #     color="#444444", linespacing=1.45,
            #     bbox=dict(boxstyle="round,pad=0.4", facecolor="#F6F6F8",
            #               edgecolor="#CFCFD6", linewidth=0.7),
            # )
            # ax.legend(
            #     handles=[
            #         Line2D(
            #             [],
            #             [],
            #             color=GRID,
            #             linewidth=1.6,
            #             linestyle="-",
            #             label="Grid edge (undirected)",
            #         ),
            #         Line2D(
            #             [],
            #             [],
            #             color=FLOW,
            #             linewidth=1.6,
            #             linestyle="-",
            #             label="Vortex edge (directed)",
            #         ),
            #         Line2D(
            #             [],
            #             [],
            #             color=WRAP,
            #             linewidth=1.4,
            #             linestyle="-",
            #             marker="o",
            #             ms=4,
            #             mfc="white",
            #             mec=WRAP,
            #             label="Periodic neighbour (wraps around)",
            #         ),
            #         Line2D(
            #             [],
            #             [],
            #             color=REGION_EDGE,
            #             linewidth=0.9,
            #             linestyle=(0, (5, 4)),
            #             label=rf"Vortex region, $r = {self.config['radius']}$",
            #         ),
            #     ],
            #     loc="upper center",
            #     bbox_to_anchor=(0.5, -0.0),
            #     ncol=2,
            #     frameon=False,
            #     handletextpad=0.6,
            #     columnspacing=1.2,
            #     labelspacing=0.5,
            # )
            # ax.set_title("Directed vortex on a periodic grid", fontsize=8.5, pad=6)
            self.square_axes(ax, pad=FIGURE_MARGIN)
            fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

        if not self.verbose:
            plt.close()
        plt.show()

        return fig


if __name__ == "__main__":
    run()
