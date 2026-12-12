"""
Experiment: Frequency Ordering Advection-Diffusion Vortex

This experiment demonstrates the use of advection-diffusion operators
for signal processing on directed graphs.
"""

import os
import json
from datetime import datetime

import numpy as np
from scipy.sparse.linalg import svds

# Get the directory of this script for relative paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(EXPERIMENT_DIR, "data")
RESULTS_DIR = os.path.join(EXPERIMENT_DIR, "results")

ORDERING_STYLE = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 8,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "axes.titlesize": 9,
}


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

    # fig1 = experiment.run_experiment1()
    # fig2 = experiment.run_experiment2()
    # fig3 = experiment.run_experiment3()
    fig4 = experiment.run_experiment4()
    # One figure per ordering, keyed by the file name it is saved under.
    figures5 = experiment.run_experiment5(n_show=60)

    # fig6 = experiment.run_experiment6()
    fig7 = experiment.run_experiment7()

    figure_list = [fig4, fig7] + list(figures5.values())
    filenames = [
        # "spectra_distribution.png",
        "smoothness_ordered-images.png",
        "ordering_agreement.png",
        # "dominance_bounds.png",
    ] + list(figures5.keys())
    results = {
        "config": config,
        "timestamp": datetime.now().isoformat(),
    }

    if save_results:
        from experiments.logging_utils import save_figures

        save_figures(
            figures=figure_list,
            filenames=filenames,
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
        import matplotlib.pyplot as plt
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
        self.vmin, self.vmax = -0.025, 0.025
        self.cmap = plt.get_cmap("gray")  # "RdBu_r"

        G, pos = create_torus_vortex_graph(
            length=config["length"], radius=config["radius"]
        )
        if os.path.exists(os.path.join(DATA_DIR, "operator.pkl")) and not recompute:
            self.graph = load(os.path.join(DATA_DIR, "operator.pkl"))
        else:
            self.graph = Graph(G=G, pos=pos)
            # self.graph.set_operator("advection_diffusion", normalize="left")
            self.graph.set_operator("advection_diffusion")
            save(os.path.join(DATA_DIR, "operator.pkl"), self.graph)

        if os.path.exists(os.path.join(DATA_DIR, "metrics.pkl")) and not recompute:
            self.dv_values, self.tvg_values, self.real_values, self.imag_values = load(
                os.path.join(DATA_DIR, "metrics.pkl")
            )
            if (
                self.dv_values.shape[0] != self.graph.N
            ):  # In case the graph size changed
                os.remove(os.path.join(DATA_DIR, "metrics.pkl"))
        # `or recompute`: without it, asking for a recompute skips the branch
        # above as well as this one, leaving the metrics undefined.
        if not os.path.exists(os.path.join(DATA_DIR, "metrics.pkl")) or recompute:
            os.makedirs(DATA_DIR, exist_ok=True)

            # Compute the directed variation and total variation of each eigenvector but using a normalized adjacency matrix (row-normalized) to compute the directed variation. This is because the directed variation is sensitive to the scale of the adjacency matrix, and using a normalized version provides a more consistent measure across different graphs.
            indegrees = np.sum(self.graph.adj_matrix, axis=1)
            factors_out = np.diag(
                np.divide(1, indegrees, where=np.abs(indegrees) > 1e-10)
            )
            normA = factors_out @ self.graph.adj_matrix
            self.dv_values = np.array(
                [
                    directed_variation(self.graph.operator.U[:, k].real, normA)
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
                    TV(self.graph.operator.U[:, k].real, normA)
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

    def eigenvector_image(self, index: int) -> np.ndarray:
        """Real part of eigenvector number `index`, reshaped as a square image.

        The graph is a square grid wrapped onto a torus, so the N values of an
        eigenvector can be laid back out as a sqrt(N) x sqrt(N) picture.
        """
        size = int(np.sqrt(self.graph.N))
        return self.graph.operator.U[:, index].real.reshape(size, size)

    def run_experiment1(self):
        """Spectrum of the operator in the complex plane (interactive).

        Each dot is one eigenvalue, coloured by how rough its eigenvector is
        (directed variation). In an interactive window, hovering over a dot
        pops up a thumbnail of the real part of the matching eigenvector,
        drawn the same way as the images in `run_experiment4`.
        """
        # Import necessary libraries
        import matplotlib.pyplot as plt

        eigenvalues = self.graph.operator.V

        fig, ax = plt.subplots(figsize=(5.5, 3.4), constrained_layout=True)

        dots = ax.scatter(
            eigenvalues.real,
            eigenvalues.imag,
            c="gray",
            cmap="viridis",
            s=12,
            alpha=0.85,
            edgecolors="black",
            linewidth=0.2,
        )

        # Eigenvalues sitting on this line are purely real (no rotation).
        ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.35, zorder=0)

        ax.set_xlabel("Real part", fontsize=self.fontsize + 2)
        ax.set_ylabel("Imaginary part", fontsize=self.fontsize + 2)
        ax.tick_params(axis="both", which="major", labelsize=self.fontsize + 1)
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
        ax.set_axisbelow(True)  # grid behind the points
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # cbar = fig.colorbar(dots, ax=ax, pad=0.02)
        # cbar.set_label("Directed variation", fontsize=self.fontsize + 1)
        # cbar.ax.tick_params(labelsize=self.fontsize)
        # cbar.outline.set_visible(False)

        # Plot a dashed line for advection-dominated vs diffusion-dominated eigenvalues.
        xi, xj = np.linspace(
            np.min(eigenvalues.real), np.max(eigenvalues.real), 100
        ), np.linspace(np.min(eigenvalues.imag), np.max(eigenvalues.imag), 100)
        X, Y = np.meshgrid(xi, xj)

        Z = self.graph.operator.linear_split_function(X + 1j * Y, 2)
        ax.contour(
            X,
            Y,
            Z,
            levels=[-1.0, 1.0],
            colors="blue",
            linestyles="--",
            linewidths=1.0,
            alpha=0.7,
        )

        Zp = self.graph.operator.root_split_function(X + 1j * Y, 2, 8)
        ax.contour(
            X,
            Y,
            Zp,
            levels=[-1.0, 1.0],
            colors="red",
            linestyles="--",
            linewidths=1.0,
            alpha=0.7,
        )

        # ax.legend(handles=[ax.collections[-2], ax.collections[-1]], labels=['naive split', 'split'], loc='upper right', fontsize=self.fontsize)

        self._add_hover_preview(fig, ax, dots)

        if not self.verbose:
            plt.close()
        plt.show()

        return fig

    def _add_hover_preview(self, fig, ax, dots):
        """Make the scatter `dots` show an eigenvector thumbnail on mouse hover.

        Two extra items are added to the figure and stay hidden until the mouse
        is over a dot: a small image placed next to that dot, and a red ring
        marking which dot is being previewed.
        """
        thumb_size = 0.22  # thumbnail width and height, as a fraction of the figure

        thumb_ax = fig.add_axes([0.0, 0.0, thumb_size, thumb_size])
        thumb_ax.set_in_layout(False)  # keep the automatic layout from moving it
        thumb_ax.set_xticks([])
        thumb_ax.set_yticks([])
        thumb_ax.set_visible(False)
        thumb = thumb_ax.imshow(
            self.eigenvector_image(0),
            cmap=self.cmap,
            vmin=self.vmin,
            vmax=self.vmax,
        )

        (ring,) = ax.plot(
            [],
            [],
            "o",
            markersize=10,
            markerfacecolor="none",
            markeredgecolor="red",
            markeredgewidth=1.2,
        )
        ring.set_visible(False)

        shown = {"index": None}  # what is currently previewed, to avoid redrawing

        def on_mouse_move(event):
            over_a_dot, details = (
                dots.contains(event) if event.inaxes is ax else (False, {})
            )

            # Mouse away from the points: hide the preview (once).
            if not over_a_dot:
                if shown["index"] is not None:
                    shown["index"] = None
                    thumb_ax.set_visible(False)
                    ring.set_visible(False)
                    fig.canvas.draw_idle()
                return

            index = int(details["ind"][0])
            if index == shown["index"]:
                return
            shown["index"] = index

            # Update the thumbnail, with colours symmetric around zero. The
            # scale ignores the top 1% of values so that eigenvectors
            # concentrated on a few nodes still show their structure.
            image = self.eigenvector_image(index)
            scale = max(np.percentile(np.abs(image), 99), 1e-12)
            thumb.set_data(image)
            thumb.set_clim(-scale, scale)

            eigenvalue = self.graph.operator.V[index]
            thumb_ax.set_title(
                f"#{index}   {eigenvalue.real: .3f}{eigenvalue.imag:+.3f}i",
                fontsize=self.fontsize,
            )
            ring.set_data([eigenvalue.real], [eigenvalue.imag])

            # Place the thumbnail just above/right of the dot, but keep it
            # fully inside the figure.
            x_pixel, y_pixel = ax.transData.transform(
                (eigenvalue.real, eigenvalue.imag)
            )
            x = min(x_pixel / fig.bbox.width + 0.02, 1 - thumb_size)
            y = min(y_pixel / fig.bbox.height + 0.02, 1 - thumb_size)
            thumb_ax.set_position([x, y, thumb_size, thumb_size])

            thumb_ax.set_visible(True)
            ring.set_visible(True)
            fig.canvas.draw_idle()

        fig.canvas.mpl_connect("motion_notify_event", on_mouse_move)

    def run_experiment4(self):
        # Import necessary libraries
        import matplotlib.pyplot as plt

        self.logger.info("\nExperiment 4: Smoothness ordered images")
        self.logger.info(
            "Commutator of L and L^T: %.4f" % self.graph.operator.commutator_norm()
        )

        onorm_up = svds(
            self.graph.operator.Q, k=1, return_singular_vectors=False, tol=1e-10
        )[0]
        onorm_circ = svds(
            self.graph.operator.P, k=1, return_singular_vectors=False, tol=1e-10
        )[0]
        onorm_rat = svds(
            self.graph.operator.Z, k=1, return_singular_vectors=False, tol=1e-10
        )[0]

        self.logger.info(
            "2-operator norm Lup: %.4f, Lc: %.4f, Lrat: %.4f"
            % (onorm_up, onorm_circ, onorm_rat)
        )
        self.logger.info(
            "Condition number of U: %.4f" % np.linalg.cond(self.graph.operator.U)
        )

        # Plot 4: Smoothness ordered images
        labels = ["Real", "Imaginary", "Directed \nVariation", "Total \nVariation"]
        fig = plt.figure(figsize=(6, 3), constrained_layout=True)

        nr, nc = 3, 6
        gs = fig.add_gridspec(nr, nc)

        ax_sample1 = [fig.add_subplot(gs[k, 1]) for k in range(3)]
        ax_sample2 = [fig.add_subplot(gs[k, 0]) for k in range(3)]

        ax_images_ang = [
            [fig.add_subplot(gs[k, 2 + n]) for k in range(3)] for n in range(nc - 2)
        ]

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

        poi_a = [0, 10, 25]
        poi_d = [1, 10, 25]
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
                    vmin=self.vmin,
                    vmax=self.vmax,
                    cmap=self.cmap,
                )
                ax_images_ang[odx][ridx].set_xticks([])
                ax_images_ang[odx][ridx].set_yticks([])
            ax_images_ang[odx][0].set_title(f"{labels[odx]}", fontsize=self.fontsize)

        for ridx in range(3):
            ax_sample1[ridx].imshow(
                get_image(self.graph.operator.U, poi_a[ridx]),
                vmin=self.vmin,
                vmax=self.vmax,
                cmap=self.cmap,
            )
            ax_sample1[ridx].set_xticks([])
            ax_sample1[ridx].set_yticks([])
            ax_sample1[ridx].set_title("")

        ax_sample1[0].set_title("Argument", fontsize=self.fontsize)

        for ridx in range(3):
            ax_sample2[ridx].imshow(
                get_image(self.graph.operator.U, poi_d[ridx], angle_flag=False),
                vmin=self.vmin,
                vmax=self.vmax,
                cmap=self.cmap,
            )
            ax_sample2[ridx].set_xticks([])
            ax_sample2[ridx].set_yticks([])
            ax_sample2[ridx].set_title("")
            ax_sample2[ridx].set_ylabel(
                rf"$n={poi_d[ridx]}$", fontsize=self.fontsize + 2
            )
        ax_sample2[0].set_title("Modulus", fontsize=self.fontsize)

        plt.tight_layout()
        if not self.verbose:
            plt.close()
        plt.show()

        return fig

    def frequency_orderings(self, method: str = "spectrum") -> dict:
        """The orderings of the eigenvectors that this experiment compares.

        Each entry maps a name to the list of eigenvector numbers of that
        ordering, from the lowest frequency to the highest one.

        `method` picks how the operator's process dominance test draws the
        line between an eigenvector carried mostly by advection (transport
        around the vortex) and one carried mostly by diffusion (spreading
        out). The default reads the line off the spectrum itself, so there is
        no constant to choose; see `AdvectionDiffusion.dominance_threshold`.
        """
        operator = self.graph.operator

        # Eigenvalues with a non-zero imaginary part, ranked by decreasing
        # argument: the angular ordering also used in `run_experiment4`.
        complex_ones = np.where(operator.imaginaries)[0]
        by_argument = complex_ones[
            np.argsort(operator.angular_frequencies[complex_ones])[::-1]
        ]

        by_modulus = np.argsort(operator.radial_frequencies)

        # Split the spectrum into its two physical regimes, then rank each
        # half by modulus exactly as the "Modulus" ordering above does.
        # is_advection = operator.process_dominance(method)
        # advection_by_modulus = by_modulus[is_advection[by_modulus]]
        # diffusion_by_modulus = by_modulus[~is_advection[by_modulus]]

        return {
            "Real part": np.argsort(self.real_values),
            "Imaginary part": np.argsort(np.abs(self.imag_values))[::-1],
            "Argument": by_argument,
            "Modulus": by_modulus,
            # The two smoothness measures, ranked from the smoothest
            # eigenvector upwards, so these read like the orderings above.
            "Directed variation": np.argsort(self.dv_values),
            "Total variation": np.argsort(self.tvg_values),
            # "Diffusion dominated, by modulus": diffusion_by_modulus,
            # "Advection dominated, by modulus": advection_by_modulus,
        }

    def run_experiment5(self, n_show: int = 50, n_cols: int = 10) -> dict:
        """The first `n_show` eigenvectors of every ordering, one figure each.

        Each ordering gets its own figure, a grid of eigenvector images drawn
        like the ones in `run_experiment4`: the four orderings already used in
        this experiment (real part, imaginary part, argument, modulus), plus
        the diffusion dominated and the advection dominated eigenvectors, both
        ranked by modulus.

        Read the images left to right, top to bottom; the number on the left
        of a row is the rank of its first image.

        Returns a dictionary mapping a file name to its figure, so that every
        ordering is saved as a separate picture.
        """
        # Import necessary libraries
        import matplotlib.pyplot as plt

        # cmap = "RdBu_r"  # blue = negative, white = zero, red = positive

        method = self.config.get("dominance_method", "spectrum")
        orderings = self.frequency_orderings(method)

        n_rows = int(np.ceil(n_show / n_cols))
        figures = {}

        for name, order in orderings.items():
            # A row is a little shorter than a column is wide, which pulls
            # the rows of images close to each other.
            fig, axes = plt.subplots(
                n_rows,
                n_cols,
                figsize=(1.3 * n_cols, 0.5 * n_rows + 0.5),
                constrained_layout=True,
            )
            # Squeeze out the space matplotlib leaves between the images.
            fig.get_layout_engine().set(h_pad=0.01, w_pad=0.01, hspace=0.0, wspace=0.0)
            # fig.suptitle(
            #     f"{name} ordering of eigenvectors", fontsize=self.fontsize + 6
            # )

            for position, ax in enumerate(axes.flat):
                ax.set_xticks([])
                ax.set_yticks([])

                # An ordering can hold fewer than `n_show` eigenvectors.
                if position >= min(n_show, len(order)):
                    ax.set_visible(False)
                    continue

                image = self.eigenvector_image(order[position])
                # Colours symmetric around zero, the top 1% of values ignored
                # so that eigenvectors sitting on a few nodes stay visible.
                # scale = max(np.percentile(np.abs(image), 99), 1e-12)
                # "nearest" keeps the node values crisp in such small tiles.
                ax.imshow(
                    image,
                    cmap=self.cmap,
                    vmin=self.vmin,
                    vmax=self.vmax,
                    interpolation="nearest",
                )

            # Mark the rank of the first image of each row.
            for row in range(n_rows):
                axes[row, 0].set_ylabel(
                    f"{row * n_cols + 1}",
                    fontsize=self.fontsize + 2,
                    rotation=0,
                    labelpad=10,
                )

            # "Diffusion dominated, by modulus" -> "diffusion_dominated_by_modulus"
            short_name = name.lower().replace(",", "").replace(" ", "_")
            figures[f"eigenvectors_{short_name}.png"] = fig

        # if self.logger is not None:
        #     self.logger.info(
        #         f"\nProcess dominance ({method}, threshold "
        #         f"{self.graph.operator.dominance_threshold(method): .4f}): "
        #         f"{len(orderings['Advection dominated, by modulus'])} advection "
        #         f"dominated, {len(orderings['Diffusion dominated, by modulus'])} "
        #         f"diffusion dominated eigenvectors."
        #     )

        if not self.verbose:
            plt.close("all")
        plt.show()

        return figures

    def run_experiment6(self):
        """
        The spectrum with the advection/diffusion boundaries drawn on it.

        Each boundary is one way of deciding how much rotation an eigenvector
        needs before it counts as advection dominated. None of them is a
        number typed into the config: they are read off the eigenvalues, off
        the operator's two halves, or off how directed the edges are. Drawing
        them together shows how far apart those readings are on this graph.
        """
        # Import Gyraph components
        from gyraph.utils import plot_dominance_spectrum

        methods = self.config.get(
            "dominance_bounds",
            ["spectrum", "operator", "operator_z", "directionality", "edge_count"],
        )
        fig = plot_dominance_spectrum(
            self.graph,
            methods=methods,
            split_by=self.config.get("dominance_method", "spectrum"),
            title="Vortex spectrum and the advection/diffusion bounds",
            figsize=(5.2, 3.4),
            fontsize=self.fontsize,
        )

        if self.logger is not None:
            for method in methods:
                threshold = self.graph.operator.dominance_threshold(method)
                kept = int(self.graph.operator.process_dominance(method).sum())
                self.logger.info(
                    f"  bound {method} threshold {threshold: .4f} -> "
                    f"{kept} advection dominated"
                )

        import matplotlib.pyplot as plt

        if not self.verbose:
            plt.close()
        plt.show()

        return fig

    def run_experiment7(self):
        """
        How far each smoothness measure disagrees with the frequency orderings.

        Walk the eigenvectors in one ordering, and for each of them ask where
        a different measure would have put it. A measure that agrees puts the
        points on the diagonal; one that disagrees scatters them off it.

        The left panel walks the argument (angular) ordering, which only
        covers the eigenvalues that actually rotate, and the right one walks
        the modulus ordering, which covers them all. Ranks are taken inside
        whichever set the panel shows, so the diagonal means the same thing in
        both.
        """
        # Import necessary libraries
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
        from scipy.stats import spearmanr

        operator = self.graph.operator

        # The measures to rank by, and which end of each counts as smooth.
        # "Imaginary" runs the other way, as it does in the orderings above.
        measures = {
            "DV": (self.dv_values, +1),
            "TV": (self.tvg_values, +1),
            "Real": (self.real_values, +1),
            "Imaginary": (np.abs(self.imag_values), -1),
        }
        colours = {
            "DV": "#C2453F",
            "TV": "#4C72B0",
            "Real": "#55A868",
            "Imaginary": "#E69F00",
        }
        markers = {"DV": "o", "TV": "s", "Real": "^", "Imaginary": "v"}

        rotating = np.where(operator.imaginaries)[0]
        by_argument = rotating[np.argsort(operator.angular_frequencies[rotating])[::-1]]
        by_modulus = np.argsort(operator.radial_frequencies)

        panels = [
            ("Argument", by_argument, rotating),
            ("Modulus", by_modulus, np.arange(self.graph.N)),
        ]

        with plt.rc_context(ORDERING_STYLE):
            # The panels are square (equal aspect below), so their width is
            # set by the height they are given, not by the figure width. 4.3
            # is where that width comes out level with the legend underneath.
            fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.3), constrained_layout=True)

            for ax, (panel_name, walk, members) in zip(axes, panels):
                n = len(walk)
                ax.plot(
                    [0, n],
                    [0, n],
                    color="black",
                    lw=1.0,
                    ls="--",
                    alpha=0.6,
                    zorder=4,
                    label="perfect agreement",
                )

                for name, (values, direction) in measures.items():
                    # Rank inside this panel's set, then read the rank of each
                    # eigenvector in the order the panel walks.
                    inside = direction * values[members]
                    rank_in_set = np.argsort(np.argsort(inside))
                    lookup = np.empty(self.graph.N, dtype=int)
                    lookup[members] = rank_in_set

                    agreement = spearmanr(np.arange(n), lookup[walk]).correlation
                    ax.scatter(
                        np.arange(n),
                        lookup[walk],
                        s=3.5,
                        alpha=0.35,
                        color=colours[name],
                        edgecolors="none",
                        zorder=3,
                    )
                    # A full-strength handle, since the points are faint.
                    ax.scatter(
                        [],
                        [],
                        s=22,
                        color=colours[name],
                        marker=markers[name],
                        edgecolors="black",
                        linewidth=0.4,
                        label=rf"{name}  ($\rho={agreement:+.2f}$)",
                    )

                ax.set_xlabel(f"rank - {panel_name.lower()}")
                ax.set_ylabel("rank - measure")
                ax.set_title(f"{panel_name} ({n} eigenvectors)")
                ax.set_xlim(0, n)
                ax.set_ylim(0, n)
                ax.set_aspect("equal")
                # Fewer ticks: the default put five-digit labels shoulder to
                # shoulder on the narrower panel.
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.grid(alpha=0.3, ls=":", lw=0.5, color="0.7")
                ax.set_axisbelow(True)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
                # Under the panel rather than inside it: the points reach
                # into every corner, so a legend placed in the axes covers
                # data wherever it goes. Each panel keeps its own, since the
                # correlations differ between them.
                # Two columns, so the two panels' legends stay clear of each
                # other; three columns made them run together in the middle.
                ax.legend(
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.16),
                    ncol=2,
                    frameon=False,
                    handletextpad=0.4,
                    columnspacing=1.0,
                    labelspacing=0.4,
                )

        if not self.verbose:
            plt.close()
        plt.show()

        return fig


if __name__ == "__main__":
    run()
