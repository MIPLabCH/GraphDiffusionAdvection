"""
Experiment: 3D Surface with Vortex Flow

This experiment creates a directed graph on a smooth surface
and visualizes a vortex flow pattern in 3D.
"""

import os
import json
from datetime import datetime

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.interpolate import RectBivariateSpline
import matplotlib.tri as mtri

from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Get the directory of this script for relative paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(EXPERIMENT_DIR, "data")
RESULTS_DIR = os.path.join(EXPERIMENT_DIR, "results")


def run(
    save_results: bool = True, verbose: bool = True, recompute: bool = False
) -> dict:
    """
    Run the 3D smooth surface vortex experiment.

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
    from gyraph.utils import configure_experiment_logging, set_library_log_levels

    # Set up logging
    logger = configure_experiment_logging(
        experiment_name="surface-vortex-3d",
        verbose=verbose,
        log_file=None
        if not save_results
        else os.path.join(RESULTS_DIR, "surface-vortex-3d.log"),
        results_dir=RESULTS_DIR if save_results else None,
    )

    # Suppress noisy libraries
    if not verbose:
        set_library_log_levels("ERROR")

    logger.info("=" * 60)
    logger.info("Experiment: 3D Surface with Vortex Flow")
    logger.info("=" * 60)

    # Configurationå
    config_file = os.path.join(EXPERIMENT_DIR, "config", "config.json")
    with open(config_file, "r") as f:
        config = json.load(f)
    # Select surface type from config
    logger.info(f"\nConfiguration: {config}")

    # Run Experiment with selected surface
    experiment = SmoothCurveVortex(
        config=config, verbose=verbose, logger=logger, recompute=recompute
    )

    logger.info("\nRunning experiment 1: Create and visualize vortex graph...")
    # fig1 = experiment.run_experiment()

    logger.info("\nRunning experiment 2: Visualize harmonics on vortex graph...")
    # fig2 = experiment.run_experiment2()

    fig3 = experiment.run_experiment3(show_directed=False)
    fig4 = experiment.run_experiment3(show_directed=True)

    fig5 = experiment.run_experiment4()

    figs, fig_labels = experiment.run_experiment5()

    fig6 = experiment.run_experiment6()

    results = {"config": config, "timestamp": datetime.now().isoformat()}

    if save_results:
        from experiments.logging_utils import save_figures

        # save_figures(
        #     figures=[fig1, fig1, fig2, fig2],
        #     filenames=[
        #         f"3d_{config['surface_type']}_vortex.png",
        #         f"3d_{config['surface_type']}_vortex.pdf",
        #         f"3d_{config['surface_type']}_vortex_harmonics.png",
        #         f"3d_{config['surface_type']}_vortex_harmonics.pdf",
        #     ],
        #     results_dir=RESULTS_DIR,
        #     logger=logger,
        #     dpi=600,
        # )

        save_figures(
            figures=[fig3, fig3, fig4, fig4, fig5, fig5, fig6, fig6],
            filenames=[
                f"3d_{config['surface_type']}_mesh_graph.png",
                f"3d_{config['surface_type']}_mesh_graph.pdf",
                f"3d_{config['surface_type']}_mesh_graph_directed.png",
                f"3d_{config['surface_type']}_mesh_graph_directed.pdf",
                f"3d_{config['surface_type']}_surface.png",
                f"3d_{config['surface_type']}_surface.pdf",
                f"3d_{config['surface_type']}_image_texture.png",
                f"3d_{config['surface_type']}_image_texture.pdf",
            ],
            results_dir=RESULTS_DIR,
            logger=logger,
            dpi=600,
            transparent=True,
        )

        save_figures(
            figures=figs + figs,
            filenames=[
                f"3d_{config['surface_type']}_{label}.png" for label in fig_labels
            ]
            + [f"3d_{config['surface_type']}_{label}.pdf" for label in fig_labels],
            results_dir=RESULTS_DIR,
            logger=logger,
            dpi=600,
            transparent=True,
        )

        results_file = os.path.join(RESULTS_DIR, "experiment_results.json")
        with open(results_file, "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Results saved to: {RESULTS_DIR}")

    logger.info("\n" + "=" * 60)
    logger.info("Experiment completed successfully!")
    logger.info("=" * 60 + "\n")

    return results


class SmoothCurveVortex:
    """Class to create and visualize a smooth curve with vortex flow."""

    def __init__(
        self, config: dict, verbose: bool = True, logger=None, recompute: bool = False
    ):
        from gyraph.utils import load, save
        from gyraph.graphs import Graph

        self.config = config
        self.verbose = verbose
        self.logger = logger
        self.recompute = recompute
        self.path_to_resources = "./data/mesh_graphs_data/"
        self.surface_type = config["surface_type"]
        self.grid_size = config["grid_size"]
        self.parabola_scale = config["parabola_scale"]
        self.curve_scale = config["curve_scale"]
        self.vortex_radius = config["vortex_radius"]
        self.max_distance = config["max_distance"]
        self.harmonic_idx = config["harmonic_idx"]
        self.harmonic_type = config["harmonic_type"]
        self.upsample_factor = config.get("upsample_factor", 4)
        self.azim = config.get("azim", 0)
        self.elev = config.get("elev", 0)

        grid_shape = self.grid_size * self.upsample_factor

        np.random.seed(99)
        jitter_scale = 1
        self.jitter_x = jitter_scale * np.random.random((grid_shape, grid_shape))
        self.jitter_y = jitter_scale * np.random.random((grid_shape, grid_shape))
        self.jitter_x[-1:,] = 0
        self.jitter_x[:, -1:] = 0
        self.jitter_y[-1:,] = 0
        self.jitter_y[:, -1:] = 0
        self.jitter_x[:1,] = 0
        self.jitter_x[:, :1] = 0
        self.jitter_y[:1,] = 0
        self.jitter_y[:, :1] = 0

        if os.path.exists(
            os.path.join(
                DATA_DIR,
                f"surface_vortex_graph_{self.surface_type}_{self.grid_size}_{self.vortex_radius}.pkl",
            )
        ):
            self.graph_obj = load(
                os.path.join(
                    DATA_DIR,
                    f"surface_vortex_graph_{self.surface_type}_{self.grid_size}_{self.vortex_radius}.pkl",
                )
            )
        else:
            self.logger.info(f"Creating {self.surface_type} grid...")
            if self.surface_type == "inverted_parabola":
                # Create the inverted parabola surface and node positions
                (
                    positions_3d,
                    positions_2d,
                    X,
                    Y,
                    Z,
                ) = self.create_inverted_parabola_grid()
            elif self.surface_type == "hyperbolic_paraboloid":
                # Create the hyperbolic paraboloid surface and node positions
                (
                    positions_3d,
                    positions_2d,
                    X,
                    Y,
                    Z,
                ) = self.create_hyperbolic_paraboloid_grid()
            elif self.surface_type == "two_hole_curve":
                # Create the parabola surface and node positions
                positions_3d, positions_2d, X, Y, Z = self.create_two_holes_curvature()
            else:
                raise ValueError(
                    f"Unknown surface_type: {self.surface_type}. Choose from: inverted_parabola, two_hole_curve, hyperbolic_paraboloid"
                )

            self.logger.info(f"Created grid with {len(positions_3d)} nodes")

            # Create the vortex graph
            self.logger.info("Creating vortex flow pattern...")

            G, vortex_edges, cross_vectors = self.create_vortex_graph(
                positions_3d, positions_2d
            )

            G_mesh = self.create_mesh_graph(
                positions_3d, positions_2d, connect_diagonal=True
            )

            directed_array = nx.to_numpy_array(G)
            support_array = nx.to_numpy_array(G_mesh)

            # Combine mesh and vortex edges
            lbd = 0.5
            adj_matrix = lbd * directed_array + (1 - lbd) * support_array

            self.logger.info(f"Created vortex with {len(vortex_edges)} directed edges")

            # Create graph object with NetworkX graph, adjacency matrix, and positions

            self.logger.info("Setting operator on the graph...")
            graph = Graph(adj_matrix=adj_matrix)
            graph.set_operator(name="advection_diffusion")

            graph_u = Graph(adj_matrix=support_array)
            graph_u.set_operator(name="laplacian")

            self.graph_obj = {
                "graph": graph,
                "graph_u": graph_u,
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
            # Save graph object for future use
            os.makedirs(DATA_DIR, exist_ok=True)
            save(
                os.path.join(
                    DATA_DIR,
                    f"surface_vortex_graph_{self.surface_type}_{self.grid_size}_{self.vortex_radius}.pkl",
                ),
                self.graph_obj,
            )
            self.logger.info(
                f"Saved graph data to {os.path.join(DATA_DIR, f'surface_vortex_graph_{self.surface_type}_{self.grid_size}_{self.vortex_radius}.pkl')}"
            )

    def create_inverted_parabola_grid(self):
        """
        Create a 2D grid and map it to a 3D inverted parabola surface.

        Returns
        -------
        positions_3d : dict
            Dictionary mapping node indices to 3D coordinates (x, y, z).
        positions_2d : dict
            Dictionary mapping node indices to 2D grid coordinates.
        """
        # Create a 2D grid
        x = np.linspace(-self.grid_size / 2, self.grid_size / 2, self.grid_size)
        y = np.linspace(-self.grid_size / 2, self.grid_size / 2, self.grid_size)
        X, Y = np.meshgrid(x, y)

        # Create inverted parabola: z = -(x^2 + y^2) / scale
        # This creates a bowl shape pointing downward

        Z = (
            -((self.curve_scale * X) ** 2 + (self.curve_scale * Y) ** 2)
            / self.parabola_scale
        )

        # Create node positions
        positions_3d = {}
        positions_2d = {}
        node_idx = 0

        for i in range(self.grid_size):
            for j in range(self.grid_size):
                positions_3d[node_idx] = (X[i, j], Y[i, j], Z[i, j])
                positions_2d[node_idx] = (i, j)
                node_idx += 1

        return positions_3d, positions_2d, X, Y, Z

    def create_two_holes_curvature(self):
        """
        Create a 2D grid and map it to a 3D inverted parabola surface.

        Returns
        -------
        positions_3d : dict
            Dictionary mapping node indices to 3D coordinates (x, y, z).
        positions_2d : dict
            Dictionary mapping node indices to 2D grid coordinates.
        """
        # Create a 2D grid
        x = np.linspace(-self.grid_size / 2, self.grid_size / 2, self.grid_size)
        y = np.linspace(-self.grid_size / 2, self.grid_size / 2, self.grid_size)
        X, Y = np.meshgrid(x, y)

        # Create two hole curve: z = sin(pi*x) * sin(pi*y) / scale
        Z = (
            np.sin(np.pi * X / X.max())
            * np.sin(np.pi * Y / Y.max())
            / self.parabola_scale
        )

        # Create node positions
        positions_3d = {}
        positions_2d = {}
        node_idx = 0

        for i in range(self.grid_size):
            for j in range(self.grid_size):
                positions_3d[node_idx] = (X[i, j], Y[i, j], Z[i, j])
                positions_2d[node_idx] = (i, j)
                node_idx += 1

        return positions_3d, positions_2d, X, Y, Z

    def create_hyperbolic_paraboloid_grid(self):
        """
        Create a 2D grid and map it to a 3D hyperbolic paraboloid (saddle) surface.

        The hyperbolic paraboloid is defined as z = (x² - y²) / scale, creating
        a saddle shape with positive curvature in one direction and negative in the other.

        Returns
        -------
        positions_3d : dict
            Dictionary mapping node indices to 3D coordinates (x, y, z).
        positions_2d : dict
            Dictionary mapping node indices to 2D grid coordinates.
        X, Y, Z : ndarray
            Meshgrid arrays for the surface coordinates.
        """
        # Create a 2D grid
        x = np.linspace(-self.grid_size / 2, self.grid_size / 2, self.grid_size)
        y = np.linspace(-self.grid_size / 2, self.grid_size / 2, self.grid_size)
        X, Y = np.meshgrid(x, y)

        # Create hyperbolic paraboloid (saddle surface): z = (x² - y²) / scale
        # This creates a saddle shape with opposite curvatures
        Z = (
            (self.curve_scale * X) ** 2 - (self.curve_scale * Y) ** 2
        ) / self.parabola_scale

        # Create node positions
        positions_3d = {}
        positions_2d = {}
        node_idx = 0

        for i in range(self.grid_size):
            for j in range(self.grid_size):
                positions_3d[node_idx] = (X[i, j], Y[i, j], Z[i, j])
                positions_2d[node_idx] = (i, j)
                node_idx += 1

        return positions_3d, positions_2d, X, Y, Z

    def create_vortex_graph(self, positions_3d, positions_2d):
        """
        Create a directed graph with vortex flow on the parabola surface.

        Parameters
        ----------
        positions_3d : dict
            3D positions of nodes.
        positions_2d : dict
            2D grid positions of nodes.

        Returns
        -------
        G : networkx.DiGraph
            The directed graph with vortex flow.
        """
        G = nx.DiGraph()
        num_nodes = len(positions_3d)
        G.add_nodes_from(range(num_nodes))

        # Center of the grid (center of vortex)
        center_2d = np.array([self.grid_size / 2, self.grid_size / 2])

        # Create vortex edges
        vortex_edges = []
        cross_vectors = []

        for node1 in range(num_nodes):
            pos1_2d = np.array(positions_2d[node1])

            # Check if node is within vortex radius (in 2D)
            dist_from_center = np.linalg.norm(pos1_2d - center_2d)

            if dist_from_center <= self.vortex_radius:
                for node2 in range(num_nodes):
                    if node1 == node2:
                        continue

                    pos2_2d = np.array(positions_2d[node2])

                    # Check if node2 is also within vortex radius
                    dist2_from_center = np.linalg.norm(pos2_2d - center_2d)

                    if dist2_from_center <= self.vortex_radius:
                        # Check distance between nodes (in 2D grid)
                        distance_2d = np.linalg.norm(pos1_2d - pos2_2d)

                        if distance_2d <= self.max_distance:
                            # Compute angle for vortex direction
                            # Vector from center to node1
                            vec_to_node1 = pos1_2d - center_2d
                            # Vector from node1 to node2
                            vec_between = pos2_2d - pos1_2d

                            # For vortex, we want edges that rotate counter-clockwise
                            # Use cross product to determine direction
                            cross = (
                                vec_to_node1[0] * vec_between[1]
                                - vec_to_node1[1] * vec_between[0]
                            )

                            # Also check that nodes are at similar distances from center
                            radius_diff = abs(dist_from_center - dist2_from_center)

                            # Add edge if it follows vortex pattern
                            if cross < 0 and radius_diff < 2.0:
                                vortex_edges.append((node1, node2))
                                G.add_edge(node1, node2, weight=1)
                                cross_vectors.append(cross)

        return G, vortex_edges, cross_vectors

    def create_mesh_graph(
        self, positions_3d, positions_2d, connect_diagonal: bool = False
    ):
        """
        Create an undirected nearest-neighbor (mesh) graph from node positions.

        Parameters
        ----------
        positions_3d : dict
            3D positions of nodes keyed by node index.
        positions_2d : dict
            2D grid indices of nodes keyed by node index.
        connect_diagonal : bool, optional
            If True, also connect diagonal neighbors (8-neighborhood), otherwise
            only 4-neighborhood is used.

        Returns
        -------
        G : networkx.Graph
            Undirected mesh graph with edges between nearest neighbors.
        """
        G = nx.Graph()
        G.add_nodes_from(range(len(positions_3d)))

        # Fast lookup from (i, j) grid coordinate to node index
        idx_from_ij = {ij: n for n, ij in positions_2d.items()}

        for node, (i, j) in positions_2d.items():
            neighbor_ij = []
            # 4-neighborhood
            if i + 1 < self.grid_size:
                neighbor_ij.append((i + 1, j))
            if j + 1 < self.grid_size:
                neighbor_ij.append((i, j + 1))
            # Optional 8-neighborhood
            if connect_diagonal:
                if i + 1 < self.grid_size and j + 1 < self.grid_size:
                    neighbor_ij.append((i + 1, j + 1))
                if i + 1 < self.grid_size and j - 1 >= 0:
                    neighbor_ij.append((i + 1, j - 1))

            for nij in neighbor_ij:
                neigh = idx_from_ij.get(nij)
                if neigh is None:
                    continue
                # Weight by Euclidean distance in 3D
                # p1 = np.asarray(positions_3d[node])
                # p2 = np.asarray(positions_3d[neigh])
                # dist = float(np.linalg.norm(p1 - p2))
                # G.add_edge(node, neigh, weight=dist)
                G.add_edge(node, neigh, weight=1)

        return G

    def run_experiment(self):
        """
        Run the complete experiment: create graph and visualize.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The 3D visualization figure.
        graph_obj : dict
            Dictionary containing graph information (NetworkX graph, adjacency matrix, positions).
        """
        self.logger.info("Creating 3D visualization...")

        positions_3d = self.graph_obj["pos_3d"]
        vortex_edges = self.graph_obj["vortex_edges"]
        X = self.graph_obj["X"]
        Y = self.graph_obj["Y"]
        Z = self.graph_obj["Z"]

        # Create 3D visualization
        fig = plt.figure(figsize=(4, 3))
        ax = fig.add_subplot(111, projection="3d")

        # Plot the parabola surface
        ax.plot_surface(X, Y, Z, alpha=0.3, cmap="viridis", edgecolor="none")

        # Plot nodes
        node_positions = np.array([positions_3d[i] for i in range(len(positions_3d))])
        ax.scatter(
            node_positions[:, 0],
            node_positions[:, 1],
            node_positions[:, 2],
            c="black",
            s=1,
            alpha=0.6,
            label="Graph Nodes",
        )

        # Plot vortex edges with arrows
        for edge in vortex_edges:
            start_pos = np.array(positions_3d[edge[0]])
            end_pos = np.array(positions_3d[edge[1]])
            direction = end_pos - start_pos

            # Draw arrow
            ax.quiver(
                start_pos[0],
                start_pos[1],
                start_pos[2],
                direction[0],
                direction[1],
                direction[2],
                color="red",
                alpha=0.0,
                # arrow_length_ratio=0.3,
                linewidth=0.8,
                # Make arrowheads visible in 3D: use a fixed arrow length and a larger head
                normalize=False,
                length=1,
                arrow_length_ratio=0.0,
            )

            # Overlay arrowhead in a different color (approximated with a short quiver at the tip)
            head_color = "red"
            head_frac = 0.3  # fraction of arrow length used for head
            dnorm = float(np.linalg.norm(direction))

            if dnorm > 0:
                dir_unit = direction / (dnorm + 1e-12)
                head_len = dnorm * head_frac
                head_start = end_pos - dir_unit * head_len

                ax.quiver(
                    head_start[0],
                    head_start[1],
                    head_start[2],
                    dir_unit[0],
                    dir_unit[1],
                    dir_unit[2],
                    color=head_color,
                    alpha=1,
                    linewidth=0.9,
                    normalize=False,
                    length=head_len,
                    arrow_length_ratio=0.5,
                )

        # Set labels and title
        ax.set_xlabel("X", fontsize=4.5, labelpad=2)
        ax.set_ylabel("Y", fontsize=4.5, labelpad=2)
        ax.set_zlabel("Z", fontsize=4.5, labelpad=2)
        ax.set_title(
            f"3D {self.surface_type.replace('_', ' ').title()} with Vortex Flow",
            fontsize=4.5,
            pad=2,
        )
        ax.legend()
        ax.set_zlim(1.5 * Z.min(), 1.5 * Z.max())

        # Set viewing angle for better visualization
        ax.view_init(elev=self.config["elev"], azim=self.config["azim"])

        if not self.verbose:
            plt.close()
        plt.show()

        return fig

    def run_experiment2(self):
        graph = self.graph_obj["graph"]
        if self.harmonic_type == "angular":
            signal = graph.operator.U[
                :, graph.operator.angular_order[self.harmonic_idx]
            ].real
        elif self.harmonic_type == "radial":
            # Take first non-zero radial harmonic
            non_zero_harmonic = np.where(graph.operator.V != 0)[0][
                self.harmonic_idx - 1
            ]
            signal = graph.operator.U[:, non_zero_harmonic].real
        else:
            raise ValueError(
                f"Unknown harmonic_type: {self.harmonic_type}. Choose from: angular, radial"
            )

        # Recreate the same node positions used in run_experiment (deterministic from config)
        if self.surface_type == "inverted_parabola":
            positions_3d, _, X, Y, Z = self.create_inverted_parabola_grid()
        elif self.surface_type == "hyperbolic_paraboloid":
            positions_3d, _, X, Y, Z = self.create_hyperbolic_paraboloid_grid()
        elif self.surface_type == "two_hole_curve":
            positions_3d, _, X, Y, Z = self.create_two_holes_curvature()

        sig = np.asarray(signal).reshape(-1)
        if sig.shape[0] != len(positions_3d):
            raise ValueError(
                f"Signal length ({sig.shape[0]}) does not match number of nodes ({len(positions_3d)})."
            )

        S = sig.reshape(self.grid_size, self.grid_size)
        cmap = plt.get_cmap("RdBu_r")
        # Other nice diverging colormaps to try: "RdBu", "PRGn", "BrBG", "PuOr"
        symmetric_vminmax = max(abs(np.nanmin(S)), abs(np.nanmax(S)))
        norm = plt.Normalize(vmin=-symmetric_vminmax, vmax=symmetric_vminmax)
        mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])  # needed for older Matplotlib versions
        fig = plt.figure(figsize=(4, 3))
        ax = fig.add_subplot(111, projection="3d")

        # --- Smooth the signal surface by interpolating to a finer grid ---
        upsample = int(self.config.get("upsample_factor", 4))
        self.logger.info(
            f"Upsampling signal surface by factor of {upsample} for smoother visualization..."
        )

        if upsample > 1:
            x1d = X[0, :]  # original x-grid
            y1d = Y[:, 0]  # original y-grid
            xi = np.linspace(x1d.min(), x1d.max(), self.grid_size * upsample)
            yi = np.linspace(y1d.min(), y1d.max(), self.grid_size * upsample)
            Xf, Yf = np.meshgrid(xi, yi)
            np.random.seed(99)
            jitter_scale = 1
            jitter_x = jitter_scale * np.random.random(Xf.shape)
            jitter_y = jitter_scale * np.random.random(Yf.shape)
            jitter_x[-1:,] = 0
            jitter_x[:, -1:] = 0
            jitter_y[-1:,] = 0
            jitter_y[:, -1:] = 0
            jitter_x[:1,] = 0
            jitter_x[:, :1] = 0
            jitter_y[:1,] = 0
            jitter_y[:, :1] = 0

            Xf += jitter_x
            Yf += jitter_y

            try:
                # Small positive 's' gives slight smoothing; 0.0 is pure interpolation
                smooth_s = float(self.config.get("upsample_smooth_s", 0.0))
                spline = RectBivariateSpline(y1d, x1d, S, kx=3, ky=3, s=smooth_s)
                Sf = spline(yi, xi)
            except Exception:
                # Fallback: bilinear-like upsampling (no extra dependency)
                Sf = np.repeat(np.repeat(S, upsample, axis=0), upsample, axis=1)

            # Recompute surface z on the finer grid (keeps exact geometry)
            if self.config["surface_type"] == "inverted_parabola":
                Zf = (
                    -((self.curve_scale * Xf) ** 2 + (self.curve_scale * Yf) ** 2)
                    / self.parabola_scale
                )
            elif self.config["surface_type"] == "hyperbolic_paraboloid":
                Zf = (
                    (self.curve_scale * Xf) ** 2 - (self.curve_scale * Yf) ** 2
                ) / self.parabola_scale
            elif self.config["surface_type"] == "two_hole_curve":
                Zf = (
                    np.sin(np.pi * Xf / Xf.max())
                    * np.sin(np.pi * Yf / Yf.max())
                    / self.parabola_scale
                )

            facecolors_f = cmap(norm(Sf)).reshape(-1, 4)

            tri = mtri.Triangulation(Xf.flatten(), Yf.flatten())
            tri_facescolors_f = facecolors_f[tri.triangles].mean(axis=1)
            surf = ax.plot_trisurf(
                Xf.flatten(),
                Yf.flatten(),
                Zf.flatten(),
                triangles=tri.triangles,
                linewidth=0.1,
                antialiased=True,
                shade=False,
                alpha=1,
                edgecolor="black",
            )
            surf.set_facecolors(tri_facescolors_f)
        else:
            # Note that this effect of jitter is different from the one in upsampling smoothing
            np.random.seed(99)
            jitter_scale = 0.5
            jitter_x = jitter_scale * np.random.random(X.shape)
            jitter_y = jitter_scale * np.random.random(Y.shape)
            jitter_x[-1:,] = 0
            jitter_x[:, -1:] = 0
            jitter_y[-1:,] = 0
            jitter_y[:, -1:] = 0
            jitter_x[:1,] = 0
            jitter_x[:, :1] = 0
            jitter_y[:1,] = 0
            jitter_y[:, :1] = 0

            X += jitter_x
            Y += jitter_y

            # Color the *surface* by the graph signal (reshape signal back to grid)
            facecolors = cmap(norm(S)).reshape(-1, 4)

            tri = mtri.Triangulation(X.flatten(), Y.flatten())
            tri_facescolors = facecolors[tri.triangles].mean(axis=1)
            surf = ax.plot_trisurf(
                X.flatten(),
                Y.flatten(),
                Z.flatten(),
                triangles=tri.triangles,
                linewidth=0.1,
                antialiased=True,
                shade=False,
                alpha=1,
                edgecolor="black",
            )
            surf.set_facecolors(tri_facescolors)

        cbar = fig.colorbar(mappable, ax=ax, fraction=0.035, pad=-0.06, shrink=0.45)
        # cbar.set_label("Signal value")

        ax.set_xlabel("X", fontsize=4.5, labelpad=2)
        ax.set_ylabel("Y", fontsize=4.5, labelpad=2)
        ax.set_zlabel("Z", fontsize=4.5, labelpad=2)
        ax.set_title("Graph signal on 3D smooth surface", fontsize=4.5, pad=0)
        ax.view_init(elev=self.config["elev"], azim=self.config["azim"])
        ax.set_axis_off()
        ax.set_zlim(1.1 * Z.min(), 1.1 * Z.max())

        # Zoom in around the center of the surface
        zoom = float(self.config.get("zoom_factor", 0.9))  # smaller → tighter zoom
        cx = cy = 0.0
        x_half = (X.max() - X.min()) * zoom / 2.0
        y_half = (Y.max() - Y.min()) * zoom / 2.0
        ax.set_xlim(cx - x_half, cx + x_half)
        ax.set_ylim(cy - y_half, cy + y_half)

        # Reserve a fixed strip on the right for the colorbar and re-center the axes.
        ax.set_position([0.06, 0.06, 0.80, 0.88])  # [left, bottom, width, height]
        cbar.ax.set_position([0.85, 0.25, 0.03, 0.50])

        # --- Overlay simple vortex-direction arrows on the surface ---
        try:
            stride = int(max(1, self.grid_size // 7))

            # Rebuild a clean (non-jittered) grid for arrow placement
            x = np.linspace(-self.grid_size / 2, self.grid_size / 2, self.grid_size)
            y = np.linspace(-self.grid_size / 2, self.grid_size / 2, self.grid_size)
            X0, Y0 = np.meshgrid(x, y)

            if self.surface_type == "inverted_parabola":
                Z0 = (
                    -((self.curve_scale * X0) ** 2 + (self.curve_scale * Y0) ** 2)
                    / self.parabola_scale
                )
                fx = -2.0 * (self.curve_scale**2) * X0 / self.parabola_scale
                fy = -2.0 * (self.curve_scale**2) * Y0 / self.parabola_scale
            else:
                raise NotImplementedError(
                    "Vortex direction arrows currently only implemented for inverted_parabola surface."
                )

            # Select arrow anchor points inside the vortex radius (in grid-index units)
            I, J = np.indices((self.grid_size, self.grid_size))
            c = (self.grid_size - 1) / 2.0
            mask = np.sqrt((I - c) ** 2 + (J - c) ** 2) <= float(self.vortex_radius)
            mask &= (I % stride == 0) & (J % stride == 0)

            xv = X0[mask]
            yv = Y0[mask]
            zv = Z0[mask] + 10  # slight lift above surface

            # Tangential (counter-clockwise) direction field in the x-y plane
            cx, cy = 0.0, 0.0
            dx = -(yv - cy)
            dy = xv - cx

            # Normalize in-plane direction
            mag_xy = np.sqrt(dx * dx + dy * dy) + 1e-12
            dx /= mag_xy
            dy /= mag_xy

            # Lift to a surface-tangent 3D vector using dz = fx*dx + fy*dy
            dz = fx[mask] * dx + fy[mask] * dy

            mag_3d = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
            ux = dx / mag_3d
            uy = dy / mag_3d
            uz = dz / mag_3d

            arrow_len = float(
                self.config.get("vortex_arrow_length", 1.5)
            )  # must match quiver length

            ax.quiver(
                xv,
                yv,
                zv,
                ux,
                uy,
                uz,
                length=arrow_len,
                normalize=True,
                color="purple",
                alpha=0.7,
                linewidth=1,
                label="Vortex Direction Arrows",
            )

            cone_height = 0.45 * arrow_len
            cone_radius = 0.25 * arrow_len
            cone_sides = 14

            def _unit(v):
                n = float(np.linalg.norm(v))
                return v / (n + 1e-12)

            def _basis_from_dir(d):
                d = _unit(d)
                a = (
                    np.array([1.0, 0.0, 0.0])
                    if abs(d[0]) < 0.9
                    else np.array([0.0, 1.0, 0.0])
                )
                b1 = _unit(np.cross(d, a))
                b2 = _unit(np.cross(d, b1))
                return d, b1, b2

            tris = []
            for i in range(xv.shape[0]):
                d = np.array([ux[i], uy[i], uz[i]], dtype=float)
                d, b1, b2 = _basis_from_dir(d)

                anchor = np.array([xv[i], yv[i], zv[i]], dtype=float)
                tip = (
                    anchor + arrow_len * d
                )  # quiver uses normalized vector scaled by length

                apex = tip + (cone_height * d) / 2
                base_center = tip - (cone_height * d) / 2

                angles = np.linspace(0.0, 2.0 * np.pi, cone_sides, endpoint=False)
                circle = np.array(
                    [
                        base_center + cone_radius * (np.cos(t) * b1 + np.sin(t) * b2)
                        for t in angles
                    ],
                    dtype=float,
                )

                for k in range(cone_sides):
                    p0 = circle[k]
                    p1 = circle[(k + 1) % cone_sides]
                    tris.append([apex, p0, p1])

            cones = Poly3DCollection(
                tris,
                facecolors="purple",
                edgecolors="none",
                alpha=0.7,
            )
            ax.add_collection3d(cones)
            # ax.legend(loc=(0., 0.13), fontsize=4.5)

        except Exception as e:
            if self.logger is not None:
                self.logger.warning(f"Could not overlay vortex direction arrows: {e}")

        if not self.verbose:
            plt.close(fig)
        plt.show()

        return fig

    def run_experiment3(self, show_directed=False):
        # Surface and mesh related only

        # Recreate the same node positions used in run_experiment (deterministic from config)
        if self.surface_type == "inverted_parabola":
            positions_3d, _, X, Y, Z = self.create_inverted_parabola_grid()
        elif self.surface_type == "hyperbolic_paraboloid":
            positions_3d, _, X, Y, Z = self.create_hyperbolic_paraboloid_grid()
        elif self.surface_type == "two_hole_curve":
            positions_3d, _, X, Y, Z = self.create_two_holes_curvature()

        sig = np.zeros(len(positions_3d))

        S = sig.reshape(self.grid_size, self.grid_size)
        cmap = plt.get_cmap("RdBu_r")
        # Other nice diverging colormaps to try: "RdBu", "PRGn", "BrBG", "PuOr"
        symmetric_vminmax = 1
        norm = plt.Normalize(vmin=-symmetric_vminmax, vmax=symmetric_vminmax)
        mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])  # needed for older Matplotlib versions
        fig = plt.figure(figsize=(3, 3))
        ax = fig.add_subplot(111, projection="3d")

        # --- Smooth the signal surface by interpolating to a finer grid ---
        self.logger.info(
            f"Upsampling signal surface by factor of {self.upsample_factor} for smoother visualization..."
        )

        if self.upsample_factor > 1:
            x1d = X[0, :]  # original x-grid
            y1d = Y[:, 0]  # original y-grid
            xi = np.linspace(
                x1d.min(), x1d.max(), self.grid_size * self.upsample_factor
            )
            yi = np.linspace(
                y1d.min(), y1d.max(), self.grid_size * self.upsample_factor
            )
            Xf, Yf = np.meshgrid(xi, yi)

            Xf += self.jitter_x
            Yf += self.jitter_y

            try:
                # Small positive 's' gives slight smoothing; 0.0 is pure interpolation
                smooth_s = float(self.config.get("upsample_smooth_s", 0.0))
                spline = RectBivariateSpline(y1d, x1d, S, kx=3, ky=3, s=smooth_s)
                Sf = spline(yi, xi)
            except Exception:
                # Fallback: bilinear-like upsampling (no extra dependency)
                Sf = np.repeat(
                    np.repeat(S, self.upsample_factor, axis=0),
                    self.upsample_factor,
                    axis=1,
                )

            # Recompute surface z on the finer grid (keeps exact geometry)
            if self.config["surface_type"] == "inverted_parabola":
                Zf = (
                    -((self.curve_scale * Xf) ** 2 + (self.curve_scale * Yf) ** 2)
                    / self.parabola_scale
                )
            elif self.config["surface_type"] == "hyperbolic_paraboloid":
                Zf = (
                    (self.curve_scale * Xf) ** 2 - (self.curve_scale * Yf) ** 2
                ) / self.parabola_scale
            elif self.config["surface_type"] == "two_hole_curve":
                Zf = (
                    np.sin(np.pi * Xf / Xf.max())
                    * np.sin(np.pi * Yf / Yf.max())
                    / self.parabola_scale
                )

            facecolors_f = cmap(norm(Sf)).reshape(-1, 4)

            # tri = mtri.Triangulation(Xf.flatten(), Yf.flatten())
            # tri_facescolors_f = facecolors_f[tri.triangles].mean(axis=1)
            # surf = ax.plot_trisurf(
            #     Xf.flatten(),
            #     Yf.flatten(),
            #     Zf.flatten(),
            #     triangles=tri.triangles,
            #     linewidth=0.1,
            #     antialiased=True,
            #     shade=False,
            #     alpha=1,
            #     edgecolor="black",
            # )
            # surf.set_facecolors(tri_facescolors_f)

            ax.plot_surface(
                Xf,
                Yf,
                Zf,
                facecolors=facecolors_f,
                rstride=1,
                cstride=1,
                linewidth=0.5,
                antialiased=True,
                shade=False,
                alpha=1,
                edgecolor="black",
            )

            ax.plot_wireframe(
                Xf,
                Yf,
                Zf,
                rstride=1,
                cstride=1,
                color="black",
                linewidth=0.5,
                alpha=0.6,
            )
        else:
            X += self.jitter_x
            Y += self.jitter_y

            # Color the *surface* by the graph signal (reshape signal back to grid)
            facecolors = cmap(norm(S))

            # tri = mtri.Triangulation(X.flatten(), Y.flatten())
            # tri_facescolors = facecolors[tri.triangles].mean(axis=1)
            # surf = ax.plot_trisurf(
            #     X.flatten(),
            #     Y.flatten(),
            #     Z.flatten(),
            #     triangles=tri.triangles,
            #     linewidth=0.1,
            #     antialiased=True,
            #     shade=False,
            #     alpha=1,
            #     edgecolor="black",
            # )
            # surf.set_facecolors(tri_facescolors)

            ax.plot_surface(
                X,
                Y,
                Z,
                facecolors=facecolors,
                rstride=1,
                cstride=1,
                linewidth=0.5,
                antialiased=True,
                shade=False,
                alpha=1,
                edgecolor="black",
            )

            ax.plot_wireframe(
                X,
                Y,
                Z,
                rstride=1,
                cstride=1,
                color="black",
                linewidth=0.5,
                alpha=0.6,
            )

        ax.set_xlabel("X", fontsize=4.5, labelpad=2)
        ax.set_ylabel("Y", fontsize=4.5, labelpad=2)
        ax.set_zlabel("Z", fontsize=4.5, labelpad=2)
        # ax.set_title("Graph signal on 3D smooth surface", fontsize=4.5, pad=0)
        ax.view_init(elev=self.config["elev"], azim=self.config["azim"])
        ax.set_axis_off()
        ax.set_zlim(1.1 * Z.min(), 1.1 * Z.max())

        # Zoom in around the center of the surface
        zoom = float(self.config.get("zoom_factor", 0.9))  # smaller → tighter zoom
        cx = cy = 0.0
        x_half = (X.max() - X.min()) * zoom / 2.0
        y_half = (Y.max() - Y.min()) * zoom / 2.0
        ax.set_xlim(cx - x_half, cx + x_half)
        ax.set_ylim(cy - y_half, cy + y_half)

        if show_directed:
            stride = max(1, self.grid_size // 6)
            x = np.linspace(-self.grid_size / 2, self.grid_size / 2, self.grid_size)
            y = np.linspace(-self.grid_size / 2, self.grid_size / 2, self.grid_size)
            X0, Y0 = np.meshgrid(x, y)

            if self.surface_type == "inverted_parabola":
                Z0 = (
                    -((self.curve_scale * X0) ** 2 + (self.curve_scale * Y0) ** 2)
                    / self.parabola_scale
                )
                fx = -2.0 * (self.curve_scale**2) * X0 / self.parabola_scale
                fy = -2.0 * (self.curve_scale**2) * Y0 / self.parabola_scale
            elif self.surface_type == "hyperbolic_paraboloid":
                Z0 = (
                    (self.curve_scale * X0) ** 2 - (self.curve_scale * Y0) ** 2
                ) / self.parabola_scale
                fx = 2.0 * (self.curve_scale**2) * X0 / self.parabola_scale
                fy = -2.0 * (self.curve_scale**2) * Y0 / self.parabola_scale
            elif self.surface_type == "two_hole_curve":
                Z0 = (
                    np.sin(np.pi * X0 / X0.max())
                    * np.sin(np.pi * Y0 / Y0.max())
                    / self.parabola_scale
                )
                fx = (
                    (np.pi / X0.max())
                    * np.cos(np.pi * X0 / X0.max())
                    * np.sin(np.pi * Y0 / Y0.max())
                    / self.parabola_scale
                )
                fy = (
                    (np.pi / Y0.max())
                    * np.sin(np.pi * X0 / X0.max())
                    * np.cos(np.pi * Y0 / Y0.max())
                    / self.parabola_scale
                )

            I, J = np.indices((self.grid_size, self.grid_size))
            c = (self.grid_size - 1) / 2.0
            mask = np.sqrt((I - c) ** 2 + (J - c) ** 2) <= float(self.vortex_radius)
            mask &= (I % stride == 0) & (J % stride == 0)

            xv = X0[mask]
            yv = Y0[mask]
            zv = Z0[mask]

            dx = -(yv - 0.0)
            dy = xv - 0.0
            mag_xy = np.sqrt(dx * dx + dy * dy) + 1e-12
            dx /= mag_xy
            dy /= mag_xy

            dz = fx[mask] * dx + fy[mask] * dy
            mag_3d = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
            ux = dx / mag_3d
            uy = dy / mag_3d
            uz = dz / mag_3d

            # lift arrows off the surface along the surface normal so they stay visible
            normals = np.stack([-fx[mask], -fy[mask], np.ones_like(fx[mask])], axis=1)
            normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
            arrow_len = float(self.config.get("vortex_arrow_length", 1.8))
            lift = arrow_len * 0.5  # lift a bit higher so they are not occluded
            anchors = np.stack([xv, yv, zv], axis=1) + lift * normals

            q = ax.quiver(
                anchors[:, 0],
                anchors[:, 1],
                anchors[:, 2],
                ux,
                uy,
                uz,
                length=arrow_len,
                normalize=True,
                color="red",
                alpha=0.95,
                linewidth=2.3,
                label="Vortex direction",
            )
            # Force visibility over the surface
            q.set_zorder(100)

            cone_height = 0.6 * arrow_len
            cone_radius = 0.3 * arrow_len
            cone_sides = 50

            def _unit(v):
                n = float(np.linalg.norm(v))
                return v / (n + 1e-12)

            def _basis_from_dir(d):
                d = _unit(d)
                a = (
                    np.array([1.0, 0.0, 0.0])
                    if abs(d[0]) < 0.9
                    else np.array([0.0, 1.0, 0.0])
                )
                b1 = _unit(np.cross(d, a))
                b2 = _unit(np.cross(d, b1))
                return d, b1, b2

            tris = []
            for i in range(xv.shape[0]):
                d = np.array([ux[i], uy[i], uz[i]], dtype=float)
                d, b1, b2 = _basis_from_dir(d)

                anchor = anchors[i]
                tip = anchor + (arrow_len + 0.5) * d
                apex = tip
                base_center = tip - cone_height * d

                angles = np.linspace(0.0, 2.0 * np.pi, cone_sides, endpoint=False)
                circle = np.array(
                    [
                        base_center + cone_radius * (np.cos(t) * b1 + np.sin(t) * b2)
                        for t in angles
                    ],
                    dtype=float,
                )

                for k in range(cone_sides):
                    p0 = circle[k]
                    p1 = circle[(k + 1) % cone_sides]
                    tris.append([apex, p0, p1])

            cones = Poly3DCollection(
                tris,
                facecolors="red",
                edgecolors="none",
                alpha=0.95,
            )
            cones.set_zsort("max")
            cones.set_zorder(11)
            ax.add_collection3d(cones)

        fig.tight_layout()
        if not self.verbose:
            plt.close(fig)
        plt.show()

        return fig

    def run_experiment4(self):
        # Surface and mesh related only

        # Recreate the same node positions used in run_experiment (deterministic from config)
        if self.surface_type == "inverted_parabola":
            positions_3d, _, X, Y, Z = self.create_inverted_parabola_grid()
        elif self.surface_type == "hyperbolic_paraboloid":
            positions_3d, _, X, Y, Z = self.create_hyperbolic_paraboloid_grid()
        elif self.surface_type == "two_hole_curve":
            positions_3d, _, X, Y, Z = self.create_two_holes_curvature()

        sig = np.zeros(len(positions_3d))

        S = sig.reshape(self.grid_size, self.grid_size)
        cmap = plt.get_cmap("RdBu_r")
        # Other nice diverging colormaps to try: "RdBu", "PRGn", "BrBG", "PuOr"
        symmetric_vminmax = 1
        norm = plt.Normalize(vmin=-symmetric_vminmax, vmax=symmetric_vminmax)
        mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])  # needed for older Matplotlib versions
        fig = plt.figure(figsize=(3, 3))
        ax = fig.add_subplot(111, projection="3d")

        # --- Smooth the signal surface by interpolating to a finer grid ---
        upsample = 5
        self.logger.info(
            f"Upsampling signal surface by factor of {upsample} for smoother visualization..."
        )
        x1d = X[0, :]  # original x-grid
        y1d = Y[:, 0]  # original y-grid
        xi = np.linspace(x1d.min(), x1d.max(), self.grid_size * upsample)
        yi = np.linspace(y1d.min(), y1d.max(), self.grid_size * upsample)
        Xf, Yf = np.meshgrid(xi, yi)

        try:
            # Small positive 's' gives slight smoothing; 0.0 is pure interpolation
            smooth_s = float(self.config.get("upsample_smooth_s", 0.0))
            spline = RectBivariateSpline(y1d, x1d, S, kx=3, ky=3, s=smooth_s)
            Sf = spline(yi, xi)
        except Exception:
            # Fallback: bilinear-like upsampling (no extra dependency)
            Sf = np.repeat(np.repeat(S, upsample, axis=0), upsample, axis=1)

        # Recompute surface z on the finer grid (keeps exact geometry)
        if self.config["surface_type"] == "inverted_parabola":
            Zf = (
                -((self.curve_scale * Xf) ** 2 + (self.curve_scale * Yf) ** 2)
                / self.parabola_scale
            )
        elif self.config["surface_type"] == "hyperbolic_paraboloid":
            Zf = (
                (self.curve_scale * Xf) ** 2 - (self.curve_scale * Yf) ** 2
            ) / self.parabola_scale
        elif self.config["surface_type"] == "two_hole_curve":
            Zf = (
                np.sin(np.pi * Xf / Xf.max())
                * np.sin(np.pi * Yf / Yf.max())
                / self.parabola_scale
            )

        facecolors_f = cmap(norm(Sf))

        # # Plot the upsampled surface points instead of the coarse node positions
        # pts = np.column_stack([Xf.ravel(), Yf.ravel(), Zf.ravel()])
        # # pts = np.array(list(self.graph_obj["pos_3d"].values()))
        # ax.scatter(
        #     pts[:, 0],
        #     pts[:, 1],
        #     pts[:, 2],
        #     s=0.5,
        #     c="red",
        #     alpha=0.9,
        #     edgecolors="black",
        #     linewidths=0.001,
        # )

        ax.plot_surface(
            Xf,
            Yf,
            Zf,
            facecolors=facecolors_f,
            rstride=1,
            cstride=1,
            linewidth=0.0,
            antialiased=True,
            shade=True,
            alpha=0.6,
        )
        # Re-plot without any striding artifacts by triangulating the surface
        # ax.collections.clear()
        # tri = mtri.Triangulation(Xf.flatten(), Yf.flatten())
        # tri_facecolors = facecolors_f.reshape(-1, 4)[tri.triangles].mean(axis=1)
        # surf = ax.plot_trisurf(
        #     Xf.flatten(),
        #     Yf.flatten(),
        #     Zf.flatten(),
        #     triangles=tri.triangles,
        #     linewidth=0.0,
        #     antialiased=True,
        #     shade=True,
        #     # alpha=1,
        # )
        # gray_color = np.tile((0.9, 0.9, 0.9, 1.0), (tri.triangles.shape[0], 1))
        # surf.set_facecolors(gray_color)

        ax.set_xlabel("X", fontsize=4.5, labelpad=2)
        ax.set_ylabel("Y", fontsize=4.5, labelpad=2)
        ax.set_zlabel("Z", fontsize=4.5, labelpad=2)
        # ax.set_title("Graph signal on 3D smooth surface", fontsize=4.5, pad=0)
        ax.view_init(elev=self.config["elev"], azim=self.config["azim"])
        ax.set_axis_off()
        ax.set_zlim(1.1 * Z.min(), 1.1 * Z.max())

        # Zoom in around the center of the surface
        zoom = float(self.config.get("zoom_factor", 0.9))  # smaller → tighter zoom
        cx = cy = 0.0
        x_half = (X.max() - X.min()) * zoom / 2.0
        y_half = (Y.max() - Y.min()) * zoom / 2.0
        ax.set_xlim(cx - x_half, cx + x_half)
        ax.set_ylim(cy - y_half, cy + y_half)

        if not self.verbose:
            plt.close(fig)
        plt.show()

        return fig

    def run_experiment5(self):
        graph = self.graph_obj["graph"]
        graph_u = self.graph_obj["graph_u"]

        harmonic_indices_angular = [0]
        harmonic_indices_radial = [0]
        harmonic_indices_undirected = [0]
        # harmonic_indices_angular = np.arange(1, 11)
        # harmonic_indices_radial = np.arange(1, 11)
        # harmonic_indices_undirected = np.arange(1, 11)

        labels = ["angular", "radial", "undirected"]
        part = "imag"  # / "imag" for complex parts

        figs = []
        fig_labels = []
        for lab in labels:
            if lab == "angular":
                harmonic_indices = harmonic_indices_angular
            elif lab == "radial":
                harmonic_indices = harmonic_indices_radial
            elif lab == "undirected":
                harmonic_indices = harmonic_indices_undirected
            for idx in harmonic_indices:
                if lab == "angular":
                    signal = (
                        graph.operator.U[:, graph.operator.angular_order[idx]].real
                        if part == "real"
                        else graph.operator.U[:, graph.operator.angular_order[idx]].imag
                    )
                elif lab == "radial":
                    # # Take first non-zero radial harmonic
                    # non_zero_harmonic = np.where(graph.operator.V != 0)[0][idx]
                    non_zero_harmonic = graph.operator.radial_order[idx]
                    signal = (
                        graph.operator.U[:, non_zero_harmonic].real
                        if part == "real"
                        else graph.operator.U[:, non_zero_harmonic].imag
                    )
                elif lab == "undirected":
                    signal = (
                        graph_u.operator.U[:, idx].real
                        if part == "real"
                        else graph_u.operator.U[:, idx].imag
                    )

                fig_labels.append(f"{lab}_{part}_harmonic_{idx}")
                # Recreate the same node positions used in run_experiment (deterministic from config)
                if self.surface_type == "inverted_parabola":
                    positions_3d, _, X, Y, Z = self.create_inverted_parabola_grid()
                elif self.surface_type == "hyperbolic_paraboloid":
                    positions_3d, _, X, Y, Z = self.create_hyperbolic_paraboloid_grid()
                elif self.surface_type == "two_hole_curve":
                    positions_3d, _, X, Y, Z = self.create_two_holes_curvature()

                sig = np.asarray(signal).reshape(-1)
                if sig.shape[0] != len(positions_3d):
                    raise ValueError(
                        f"Signal length ({sig.shape[0]}) does not match number of nodes ({len(positions_3d)})."
                    )

                S = sig.reshape(self.grid_size, self.grid_size)
                cmap = plt.get_cmap("RdBu_r")

                # Slightly saturate extremes to emphasize mid-range colors
                sat = float(self.config.get("color_saturation", 0.9))  # 0<sat<=1
                vmin, vmax = np.percentile(S, [2, 98])
                span = (vmax - vmin) * 0.5
                center = (vmax + vmin) * 0.5
                vmin = center - sat * span
                vmax = center + sat * span
                norm = plt.Normalize(vmin=vmin - 5, vmax=vmax)

                mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
                mappable.set_array([])  # needed for older Matplotlib versions
                fig = plt.figure(figsize=(3, 3))
                ax = fig.add_subplot(111, projection="3d")

                # --- Smooth the signal surface by interpolating to a finer grid ---
                self.logger.info(
                    f"Upsampling signal surface by factor of {self.upsample_factor} for smoother visualization..."
                )

                print(S.shape)

                if self.upsample_factor > 1:
                    x1d = X[0, :]  # original x-grid
                    y1d = Y[:, 0]  # original y-grid
                    xi = np.linspace(
                        x1d.min(), x1d.max(), self.grid_size * self.upsample_factor
                    )
                    yi = np.linspace(
                        y1d.min(), y1d.max(), self.grid_size * self.upsample_factor
                    )
                    Xf, Yf = np.meshgrid(xi, yi)

                    Xf += self.jitter_x
                    Yf += self.jitter_y

                    try:
                        # Small positive 's' gives slight smoothing; 0.0 is pure interpolation
                        smooth_s = float(self.config.get("upsample_smooth_s", 0.0))
                        spline = RectBivariateSpline(
                            y1d, x1d, S, kx=3, ky=3, s=smooth_s
                        )
                        Sf = spline(yi, xi)

                        spline_zero = RectBivariateSpline(
                            y1d,
                            x1d,
                            np.zeros((self.grid_size, self.grid_size)),
                            kx=3,
                            ky=3,
                            s=smooth_s,
                        )
                        Sf_zero = spline_zero(yi, xi)
                    except Exception:
                        # Fallback: bilinear-like upsampling (no extra dependency)
                        Sf = np.repeat(
                            np.repeat(S, self.upsample_factor, axis=0),
                            self.upsample_factor,
                            axis=1,
                        )

                    # Recompute surface z on the finer grid (keeps exact geometry)
                    if self.config["surface_type"] == "inverted_parabola":
                        Zf = (
                            -(
                                (self.curve_scale * Xf) ** 2
                                + (self.curve_scale * Yf) ** 2
                            )
                            / self.parabola_scale
                        )
                    elif self.config["surface_type"] == "hyperbolic_paraboloid":
                        Zf = (
                            (self.curve_scale * Xf) ** 2 - (self.curve_scale * Yf) ** 2
                        ) / self.parabola_scale
                    elif self.config["surface_type"] == "two_hole_curve":
                        Zf = (
                            np.sin(np.pi * Xf / Xf.max())
                            * np.sin(np.pi * Yf / Yf.max())
                            / self.parabola_scale
                        )

                    facecolors_f = cmap(norm(Sf)).reshape(-1, 4)
                    facecolors_zero = cmap(norm(Sf_zero))

                    tri = mtri.Triangulation(Xf.flatten(), Yf.flatten())
                    tri_facescolors_f = facecolors_f[tri.triangles].mean(axis=1)
                    surf = ax.plot_trisurf(
                        Xf.flatten(),
                        Yf.flatten(),
                        Zf.flatten(),
                        triangles=tri.triangles,
                        linewidth=0.1,
                        antialiased=True,
                        shade=False,
                        alpha=1,
                        edgecolor="black",
                    )
                    surf.set_facecolors(tri_facescolors_f)

                    ax.plot_surface(
                        Xf,
                        Yf,
                        Zf,
                        facecolors=facecolors_zero,
                        rstride=1,
                        cstride=1,
                        linewidth=0.0,
                        antialiased=True,
                        shade=True,
                        alpha=0.6,
                    )

                    # Plot the upsampled surface points instead of the coarse node positions
                    pts = np.column_stack([Xf.ravel(), Yf.ravel(), Zf.ravel()])
                    ax.scatter(
                        pts[:, 0],
                        pts[:, 1],
                        pts[:, 2],
                        s=0.5,
                        c=facecolors_f,
                        alpha=0.9,
                        edgecolors="black",
                        linewidths=0.001,
                    )

                else:
                    # Note that this effect of jitter is different from the one in upsampling smoothing

                    X += self.jitter_x
                    Y += self.jitter_y

                    # Color the *surface* by the graph signal (reshape signal back to grid)
                    facecolors = cmap(norm(S)).reshape(-1, 4)
                    facecolors_zero = cmap(norm(np.zeros(S.shape)))
                    # Override with solid white facecolors (including alpha channel)
                    # Make the surface fully transparent so only the black edges remain visible
                    facecolors_zero = np.ones((*S.shape, 4))
                    # RGBA all zeros => invisible faces

                    # tri = mtri.Triangulation(X.flatten(), Y.flatten())
                    # tri_facescolors = facecolors_zero.reshape(-1, 4)[tri.triangles].mean(axis=1)
                    # tri_facescolors = np.tile((0.7, 0.7, 0.7, 0.8), (tri.triangles.shape[0], 1))
                    # surf = ax.plot_trisurf(
                    #     X.flatten(),
                    #     Y.flatten(),
                    #     Z.flatten(),
                    #     triangles=tri.triangles,
                    #     linewidth=0.8,
                    #     antialiased=True,
                    #     shade=True,
                    #     alpha=0.8,
                    #     edgecolor="black",
                    # )
                    # surf.set_facecolors(tri_facescolors)

                    print(facecolors_zero.shape)
                    print(facecolors_zero)
                    ax.plot_surface(
                        X,
                        Y,
                        Z,
                        facecolors=facecolors_zero,
                        rstride=1,
                        cstride=1,
                        linewidth=0.5,
                        antialiased=True,
                        shade=False,
                        alpha=1,
                        edgecolor="black",
                    )

                    ax.plot_wireframe(
                        X,
                        Y,
                        Z,
                        rstride=1,
                        cstride=1,
                        color="black",
                        linewidth=0.5,
                        alpha=0.6,
                    )

                    # # Plot the upsampled surface points instead of the coarse node positions
                    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
                    ax.scatter(
                        pts[:, 0],
                        pts[:, 1],
                        pts[:, 2],
                        s=30,
                        c=facecolors,
                        alpha=0.9,
                        edgecolors="black",
                        linewidths=0.1,
                    )

                ax.set_xlabel("X", fontsize=4.5, labelpad=2)
                ax.set_ylabel("Y", fontsize=4.5, labelpad=2)
                ax.set_zlabel("Z", fontsize=4.5, labelpad=2)
                ax.view_init(elev=self.config["elev"], azim=self.config["azim"])
                ax.set_axis_off()
                ax.set_zlim(1.1 * Z.min(), 1.1 * Z.max())

                # Zoom in around the center of the surface
                zoom = float(
                    self.config.get("zoom_factor", 0.9)
                )  # smaller → tighter zoom
                cx = cy = 0.0
                x_half = (X.max() - X.min()) * zoom / 2.0
                y_half = (Y.max() - Y.min()) * zoom / 2.0
                ax.set_xlim(cx - x_half, cx + x_half)
                ax.set_ylim(cy - y_half, cy + y_half)

                # Reserve a fixed strip on the right for the colorbar and re-center the axes.
                # ax.set_position(

                # [0.01, 0.06, 0.8, 0.88]
                # )  # [left, bottom, width, height]
                # cbar = fig.colorbar(
                # mappable, ax=ax, fraction=0.035, pad=-0.06, shrink=0.45
                # )
                # # # Remove colorbar ticks
                # cbar.set_ticks([])
                # cbar.set_ticklabels([])

                # cbar.ax.set_position([0.85, 0.25, 0.03, 0.50])
                # Remove any extra whitespace outside the plot area
                fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
                ax.set_position([0, 0, 1, 1])

                fig.tight_layout()

                figs.append(fig)
                if not self.verbose:
                    plt.close(fig)
                plt.show()

        return figs, fig_labels

    def run_experiment6(self):
        import cv2
        from gyraph.filters import SpectralFilter

        graph_u = self.graph_obj["graph_u"]

        # Recreate the same node positions used in run_experiment (deterministic from config)
        if self.surface_type == "inverted_parabola":
            _, _, X, Y, Z = self.create_inverted_parabola_grid()
        elif self.surface_type == "hyperbolic_paraboloid":
            _, _, X, Y, Z = self.create_hyperbolic_paraboloid_grid()
        elif self.surface_type == "two_hole_curve":
            _, _, X, Y, Z = self.create_two_holes_curvature()

        img_signal = (
            cv2.imread(os.path.join(DATA_DIR, "smiley.png"))[:, :, ::-1] / 255.0
        )

        fig = plt.figure(figsize=(3, 3))
        ax = fig.add_subplot(111, projection="3d")

        # --- Smooth the signal surface by interpolating to a finer grid ---
        self.logger.info(
            f"Upsampling signal surface by factor of {self.upsample_factor} for smoother visualization..."
        )

        # img_signal = cv2.resize(img_signal, (self.grid_size * self.upsample_factor, self.grid_size * self.upsample_factor))[:, ::-1]
        # img_signal = np.linalg.norm(cv2.resize(img_signal, (self.grid_size * self.upsample_factor, self.grid_size * self.upsample_factor))[:, ::-1], axis=2)
        img_signal = cv2.resize(
            img_signal,
            (
                self.grid_size * self.upsample_factor,
                self.grid_size * self.upsample_factor,
            ),
            interpolation=cv2.INTER_NEAREST,
        )[:, ::-1, 0]
        img_signal = img_signal.max() - img_signal  # invert for better visibility

        # S = np.ones((self.grid_size * self.upsample_factor, self.grid_size * self.upsample_factor, 4))
        # S[:, :, :3] = img_signal[:, :, :3]

        S = img_signal.flatten()
        spectre = SpectralFilter(graph_u)
        heat_kernel1 = graph_u.operator.low_pass_kernel(limfreq=graph_u.N // 20)
        heat_kernel2 = graph_u.operator.low_pass_kernel(limfreq=graph_u.N // 2)

        S1 = spectre.apply(S, heat_kernel1)
        S2 = spectre.apply(S, heat_kernel2)
        S = 1 * S1 + 1 * S2

        cmap = plt.get_cmap("RdBu_r")

        # Slightly saturate extremes to emphasize mid-range colors
        sat = float(self.config.get("color_saturation", 1))  # 0<sat<=1
        vmin, vmax = np.percentile(S, [2, 98])
        span = (vmax - vmin) * 0.5
        center = (vmax + vmin) * 0.5
        vmin = center - sat * span
        vmax = center + sat * span
        # norm = plt.Normalize(vmin=vmin-0.25, vmax=vmax+0.25)
        norm = plt.Normalize(vmin=vmin - 0.5, vmax=vmax + 0.25)

        mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])  # needed for older Matplotlib versions

        # S[:, :, 3] = 1 # alpha channel

        plt.figure()
        plt.imshow(img_signal, cmap="gray")

        X += self.jitter_x
        Y += self.jitter_y

        # # interpolate the (resized) image onto the current (X, Y) grid
        # h, w, _ = img_signal.shape
        # x_img = np.linspace(X.min(), X.max(), w)
        # y_img = np.linspace(Y.min(), Y.max(), h)

        # S = np.ones((*X.shape, 4))
        # for c in range(3):
        #     spline = RectBivariateSpline(y_img, x_img, img_signal[:, :, c], kx=1, ky=1, s=0.0)
        #     S[:, :, c] = np.clip(spline(Y, X, grid=False).reshape(X.shape), 0.0, 1.0)
        # S[:, :, 3] = 1.0

        # Color the *surface* by the graph signal (reshape signal back to grid)
        # facecolors = S.reshape(-1, 4)
        # facecolors = cmap(norm(S)).reshape(-1, 4)
        facecolors = cmap(norm(S))
        # Override with solid white facecolors (including alpha channel)
        # Make the surface fully transparent so only the black edges remain visible
        facecolors_zero = np.ones(
            (
                self.grid_size * self.upsample_factor,
                self.grid_size * self.upsample_factor,
                4,
            )
        )
        # RGBA all zeros => invisible faces

        ax.plot_surface(
            X,
            Y,
            Z,
            facecolors=facecolors_zero,
            rstride=1,
            cstride=1,
            linewidth=0.5,
            antialiased=True,
            shade=False,
            alpha=1,
            edgecolor="black",
        )

        ax.plot_wireframe(
            X,
            Y,
            Z,
            rstride=1,
            cstride=1,
            color="black",
            linewidth=0.5,
            alpha=0.6,
        )

        # # Plot the upsampled surface points instead of the coarse node positions
        pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],
            s=30,
            c=facecolors,
            alpha=0.9,
            edgecolors="black",
            linewidths=0.1,
        )

        ax.set_xlabel("X", fontsize=4.5, labelpad=2)
        ax.set_ylabel("Y", fontsize=4.5, labelpad=2)
        ax.set_zlabel("Z", fontsize=4.5, labelpad=2)
        ax.view_init(elev=self.config["elev"], azim=self.config["azim"])
        ax.set_axis_off()
        ax.set_zlim(1.1 * Z.min(), 1.1 * Z.max())

        # Zoom in around the center of the surface
        zoom = float(self.config.get("zoom_factor", 0.9))  # smaller → tighter zoom
        cx = cy = 0.0
        x_half = (X.max() - X.min()) * zoom / 2.0
        y_half = (Y.max() - Y.min()) * zoom / 2.0
        ax.set_xlim(cx - x_half, cx + x_half)
        ax.set_ylim(cy - y_half, cy + y_half)

        # Remove any extra whitespace outside the plot area
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        ax.set_position([0, 0, 1, 1])

        fig.tight_layout()

        if not self.verbose:
            plt.close(fig)
        plt.show()

        return fig
