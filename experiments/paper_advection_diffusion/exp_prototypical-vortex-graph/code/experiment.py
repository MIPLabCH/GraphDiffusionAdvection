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

    def run_experiment1(self):
        # Import necessary libraries
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, figsize=(3, 3))

        # Aggregate one vector per node to avoid clutter
        aggregated = {}
        for u, v in self.circle_edges:
            start = np.array(self.pos_torus[u])
            end = np.array(self.pos_torus[v])
            vec = end - start
            if np.linalg.norm(vec) == 0:
                continue
            if u not in aggregated:
                aggregated[u] = vec
            else:
                aggregated[u] += vec
        # Draw a single vector per node (normalized for consistent length)
        for u, vec in aggregated.items():
            start = np.array(self.pos_torus[u])
            norm = np.linalg.norm(vec)
            if norm == 0:
                continue
            direction = vec / norm

            end = start + direction
            ax.annotate(
                "",
                xy=(end[0], end[1]),
                xytext=(start[0], start[1]),
                arrowprops=dict(
                    arrowstyle="Simple,tail_width=0.3,head_width=1,head_length=1.2",
                    facecolor="red",  # fill (body) stays red
                    edgecolor="black",  # outline stays black
                    linewidth=0.5,
                    alpha=0.9,
                    shrinkA=0,
                    shrinkB=0,
                ),
            )

        # Scatter plot of nodes
        coords = np.array(list(self.pos_torus.values()))
        ax.scatter(
            coords[:, 0],
            coords[:, 1],
            s=20,
            color="white",
            alpha=1,
            edgecolors="black",
            linewidth=1,
            zorder=5,
        )

        # # Draw undirected torus edges for context
        # for u, v in self.G_torus.edges():
        #     p1, p2 = np.array(self.pos_torus[u]), np.array(self.pos_torus[v])
        #     ax.plot(
        #         [p1[0], p2[0]],
        #         [p1[1], p2[1]],
        #         color="black",
        #         alpha=0.1,
        #         linewidth=1,
        #         linestyle="solid",
        #     )

        ax.set_aspect("equal")
        ax.axis("off")

        # ax.margins(0)
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

        if not self.verbose:
            plt.close()
        plt.show()

        return fig

    def run_experiment2(self):
        import networkx as nx
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, figsize=(3, 3))

        # Draw directed edges with arrows at the center of each edge
        for edge in self.circle_edges:
            start_pos = np.array(self.pos_torus[edge[0]])
            end_pos = np.array(self.pos_torus[edge[1]])
            direction = end_pos - start_pos
            # Normalize direction for consistent arrow size
            norm = np.linalg.norm(direction)
            if norm >= 2:
                continue

            direction *= 0.9
            end = start_pos + direction
            ax.annotate(
                "",
                xy=(end[0], end[1]),
                xytext=(start_pos[0], start_pos[1]),
                arrowprops=dict(
                    arrowstyle="Simple,tail_width=0.3,head_width=1,head_length=1.2",
                    facecolor="red",  # fill (body) stays red
                    edgecolor="black",  # outline stays black
                    linewidth=0.5,
                    alpha=0.9,
                    # connectionstyle="arc3,rad=0.2",
                    shrinkA=0,
                    shrinkB=0,
                ),
            )

        coords = np.array(list(self.pos_torus.values()))
        ax.scatter(
            coords[:, 0],
            coords[:, 1],
            s=20,
            color="white",
            alpha=1,
            edgecolors="black",
            linewidth=1,
            zorder=5,
        )

        nx.draw_networkx_edges(
            self.G_torus,
            self.pos_torus,
            edge_color="black",
            alpha=0.2,
            width=1.5,
            ax=ax,
        )

        ax.set_aspect("equal")
        ax.axis("off")

        ax.margins(0)
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

        if not self.verbose:
            plt.close()
        plt.show()

        return fig


if __name__ == "__main__":
    run()
