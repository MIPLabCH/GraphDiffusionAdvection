"""
Experiment: Physical Kernel - Advection-Diffusion Filtering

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

# Colours for the two quantities the transport kernel changes.
TURN_COLOR, GAIN_COLOR = "#C2453F", "#4C72B0"

KERNEL_STYLE = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "axes.titlesize": 8,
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
    from gyraph.utils import (
        load_json,
        configure_experiment_logging,
        set_library_log_levels,
    )

    # Set up logging
    logger = configure_experiment_logging(
        experiment_name="physical_kernel",
        verbose=verbose,
        log_file=None
        if not save_results
        else os.path.join(RESULTS_DIR, "physical_kernel.log"),
        results_dir=RESULTS_DIR if save_results else None,
    )

    # Suppress noisy libraries
    if not verbose:
        set_library_log_levels("ERROR")

    logger.info("=" * 60)
    logger.info("Experiment: Physical Kernel - Advection-Diffusion Filtering")
    logger.info("=" * 60)

    # Configuration
    config = load_json(os.path.join(EXPERIMENT_DIR, "config", "config.json"))

    logger.info(f"\nConfiguration: {config}")

    experiment = Experiments(
        config=config, verbose=verbose, logger=logger, recompute=recompute
    )
    # fig1, fig1bis = experiment.run_experiment1()
    fig2, fig2bis = experiment.run_experiment2()
    fig3, fig3bis = experiment.run_experiment3()
    # fig4 = experiment.run_experiment4()
    fig5 = experiment.run_experiment5()
    fig6 = experiment.run_experiment6()

    results = {
        "config": config,
        "timestamp": datetime.now().isoformat(),
    }

    if save_results:
        from experiments.logging_utils import save_figures

        save_figures(
            figures=[fig2, fig2bis, fig3, fig3bis, fig5, fig6],
            filenames=[
                # "vortex_transport_heat_signal.png",
                # "vortex_transport_heat_spectrum.png",
                "vortex_transport_step_signal.png",
                "vortex_transport_step_spectrum.png",
                "vortex_diffusion_step_signal.png",
                "vortex_diffusion_step_spectrum.png",
                "transport_kernel_angular_response.png",
                "process_norm_evolution.png",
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
        import networkx as nx

        # Import Gyraph components
        from gyraph.graphs import Graph
        from gyraph.filters import SpectralFilter
        from gyraph.graphs.physical_graphs import (
            create_torus_vortex_graph,
            create_inverted_parabola_grid,
            create_mesh_graph,
            create_vortex_graph_surface,
        )
        from gyraph.utils import load, save

        self.config = config
        self.verbose = verbose
        self.logger = logger
        self.recompute = recompute
        self.fontsize = 8

        self.length = config["length"]
        self.radius = config["radius"]
        self.n_iter = config["n_iter"]

        # Graph Creation 1
        # Step 1: Create a cycle graph
        G, pos = create_torus_vortex_graph(length=self.length, radius=self.radius)
        self.graph = Graph(G=G, pos=pos)
        self.graph.set_operator("advection_diffusion")
        # self.graph.set_operator("advection_diffusion", normalize="left")

        # Step 2: Define Transport and Heat Kernel and Signal
        self.hetr_kernel = SpectralFilter(self.graph)

        points = np.array(list(self.graph.pos.values()))
        shift_center = (8, 0)
        initial_signal = np.exp(
            -0.05
            * (
                (points[:, 0] - shift_center[0]) ** 2
                + (points[:, 1] - shift_center[1]) ** 2
            )
        )
        initial_signal = initial_signal / np.linalg.norm(initial_signal)
        self.vmin, self.vmax = initial_signal.min(), initial_signal.max()

        if (
            os.path.exists(os.path.join(DATA_DIR, "temporal_evolution.pkl"))
            and not self.recompute
        ):
            self.iteratives_ht, self.iteratives_h, self.iteratives_t = load(
                os.path.join(DATA_DIR, "temporal_evolution.pkl")
            )
            if (
                self.iteratives_ht[0].shape[0] != self.graph.N
            ):  # In case the graph size changed
                os.remove(os.path.join(DATA_DIR, "temporal_evolution.pkl"))

        # `or self.recompute`: without it, asking for a recompute skips the
        # branch above as well as this one, leaving the signals undefined.
        if (
            not os.path.exists(os.path.join(DATA_DIR, "temporal_evolution.pkl"))
            or self.recompute
        ):
            tkernel = self.graph.operator.transport_kernel(
                config["advection_coefficient"]
            )
            hkernel = self.graph.operator.heat_kernel(config["diffusion_coefficient"])
            thkernel = self.graph.operator.heat_transport_kernel(
                config["diffusion_coefficient"], config["advection_coefficient"]
            )

            iter_signal = initial_signal.copy()
            self.iteratives_ht = []
            for _ in tqdm(
                range(self.n_iter), disable=not self.verbose, desc="Heat Transport Step"
            ):
                iter_signal = self.hetr_kernel.apply(iter_signal, thkernel)
                self.iteratives_ht.append(iter_signal.copy())

            iter_signal = initial_signal.copy()
            self.iteratives_h = []
            for _ in tqdm(
                range(self.n_iter), disable=not self.verbose, desc="Heat Step"
            ):
                iter_signal = self.hetr_kernel.apply(iter_signal, hkernel)
                self.iteratives_h.append(iter_signal.copy())

            iter_signal = initial_signal.copy()
            self.iteratives_t = []
            for _ in tqdm(
                range(self.n_iter), disable=not self.verbose, desc="Transport Step"
            ):
                iter_signal = self.hetr_kernel.apply(iter_signal, tkernel)
                self.iteratives_t.append(iter_signal.copy())

            save(
                os.path.join(DATA_DIR, "temporal_evolution.pkl"),
                (self.iteratives_ht, self.iteratives_h, self.iteratives_t),
            )

        # Graph Creation 2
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
        self.graph2.set_operator(name="advection_diffusion", normalize="left")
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

        # Step 2: Define Transport and Heat Kernel and Signal
        self.hetr_kernel = SpectralFilter(self.graph2)

        points = np.array(list(self.graph2.pos.values()))
        center = points.mean(axis=0)
        center[0] -= 0.3

        sigma = 0.01 * np.max(points.ptp(axis=0))
        initial_signal = np.exp(
            -0.5 * np.sum((points - center) ** 2, axis=1) / (sigma**2)
        )

        initial_signal = initial_signal / np.linalg.norm(initial_signal)
        self.vmin2, self.vmax2 = initial_signal.min(), initial_signal.max()

        if (
            os.path.exists(os.path.join(DATA_DIR, "temporal_evolution2.pkl"))
            and not self.recompute
        ):
            self.iteratives_ht2, self.iteratives_h2, self.iteratives_t2 = load(
                os.path.join(DATA_DIR, "temporal_evolution2.pkl")
            )
            if (
                self.iteratives_ht2[0].shape[0] != self.graph2.N
            ):  # In case the graph size changed
                os.remove(os.path.join(DATA_DIR, "temporal_evolution2.pkl"))

        # `or self.recompute`: without it, asking for a recompute skips the
        # branch above as well as this one, leaving the signals undefined.
        if (
            not os.path.exists(os.path.join(DATA_DIR, "temporal_evolution2.pkl"))
            or self.recompute
        ):
            tkernel = self.graph2.operator.transport_kernel(
                config["advection_coefficient"]
            )
            hkernel = self.graph2.operator.heat_kernel(config["diffusion_coefficient"])
            thkernel = self.graph2.operator.heat_transport_kernel(
                config["diffusion_coefficient"], config["advection_coefficient"]
            )

            iter_signal = initial_signal.copy()
            self.iteratives_ht2 = [initial_signal.copy()]
            for _ in tqdm(
                range(self.n_iter), disable=not self.verbose, desc="Heat Transport Step"
            ):
                iter_signal = self.hetr_kernel.apply(iter_signal, thkernel)
                self.iteratives_ht2.append(iter_signal.copy())

            iter_signal = initial_signal.copy()
            self.iteratives_h2 = [initial_signal.copy()]
            for _ in tqdm(
                range(self.n_iter), disable=not self.verbose, desc="Heat Step"
            ):
                iter_signal = self.hetr_kernel.apply(iter_signal, hkernel)
                self.iteratives_h2.append(iter_signal.copy())

            iter_signal = initial_signal.copy()
            self.iteratives_t2 = [initial_signal.copy()]
            for _ in tqdm(
                range(self.n_iter), disable=not self.verbose, desc="Transport Step"
            ):
                iter_signal = self.hetr_kernel.apply(iter_signal, tkernel)
                self.iteratives_t2.append(iter_signal.copy())

            save(
                os.path.join(DATA_DIR, "temporal_evolution2.pkl"),
                (self.iteratives_ht2, self.iteratives_h2, self.iteratives_t2),
            )

    def run_experiment1(self):
        # Import necessary libraries
        import matplotlib.pyplot as plt

        # Import Gyraph components
        from gyraph.utils import smooth_1d

        # Plot 1: Heat Transport Signal Evolution
        fig1, ax = plt.subplots(1, 3, figsize=(6, 2))

        indices = [0, 60, 120]
        colors = ["black", "blue", "red"]
        for k in range(3):
            ax[k].imshow(
                self.iteratives_ht[indices[k]].real.reshape(self.length, self.length),
                cmap="gray",
                vmin=self.vmin,
                vmax=self.vmax,
            )
            for spine in ax[k].spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(colors[k])  # border color
                spine.set_linewidth(2.5)  # border thickness

            ax[k].set_xticks([])
            ax[k].set_yticks([])
            ax[k].set_xlabel(rf"Signal $\bf t_{k+1}$", fontsize=self.fontsize - 2)

        fig1.tight_layout()

        coefs = [
            np.abs(self.graph.operator.GFT(self.iteratives_ht[k]))
            / np.linalg.norm(np.abs(self.graph.operator.GFT(self.iteratives_ht[k])))
            for k in indices
        ]
        angular_smoothness = [
            np.round(self.graph.operator.angular_smoothness(self.iteratives_ht[k]), 3)
            for k in indices
        ]
        radial_smoothness = [
            np.round(self.graph.operator.radial_smoothness(self.iteratives_ht[k]), 3)
            for k in indices
        ]

        fig1bis, ax = plt.subplots(1, 1, figsize=(4, 2.5))
        markers = ["o", "s", "^"]
        for k in range(len(coefs)):
            ax.plot(
                smooth_1d(coefs[k], 200)[self.graph.operator.angular_order],
                label=r"$S^{{\uparrow}}$"
                + rf"$(\bf t_{k+1})={angular_smoothness[k]}$  "
                + r"$S^{\circ}$"
                + rf"$(\bf t_{k+1})={radial_smoothness[k]}$",
                alpha=1,
                linewidth=1.5,
                linestyle="solid",
                color=colors[k],
                marker=markers[k],
                markeredgecolor="black",
                markersize=2,
                markeredgewidth=0.5,
            )

        ax.legend(prop={"size": 9}, ncols=1)
        ax.tick_params(axis="both", which="major", labelsize=self.fontsize)
        ax.set_ylabel("Magnitude", fontsize=self.fontsize)
        ax.set_xlim(-2, 100)
        ax.set_ylim(-0.0001, 0.03)
        # ax.set_yscale("log")
        ax.grid(True, which="major", linestyle="--", linewidth=0.5)
        if not self.verbose:
            plt.close()
        plt.show()

        return fig1, fig1bis

    def run_experiment2(self):
        # Import necessary libraries
        import matplotlib.pyplot as plt
        import numpy as np

        # Plot 2: Transport Signal Evolution
        fig2, ax = plt.subplots(1, 4, figsize=(8, 2))

        # indices = [0, 120, 240, 480]
        indices = [0, 100, 200, 400]
        # derive colors from matplotlib 'Oranges' colormap
        cmap = plt.get_cmap("Oranges")
        colors = [cmap(v) for v in np.linspace(0.4, 0.95, 4)]

        # markers = ["o", "d", "v"]
        markers = [None, None, None, None]
        labels = [
            r"${\bf x}_0$",
            r"${\bf x^{\uparrow}}$",
            r"${\bf x^{\uparrow}}$",
            r"${\bf x^{\uparrow}}$",
        ]

        for k in range(4):
            ax[k].imshow(
                self.iteratives_t[indices[k]].real.reshape(self.length, self.length),
                cmap="gray",
                vmin=self.vmin + 0.02,
                vmax=self.vmax,
            )
            for spine in ax[k].spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(colors[k])  # border color
                spine.set_linewidth(1)  # border thickness

            ax[k].set_xticks([])
            ax[k].set_yticks([])
            ax[k].set_xlabel(
                labels[k], fontsize=self.fontsize + 4, fontname="Helvetica"
            )

        fig2.tight_layout()
        coefs = np.array(
            [np.abs(self.graph.operator.GFT(self.iteratives_t[k])) for k in indices]
        )
        smoothness = [
            np.round(self.graph.operator.angular_smoothness(self.iteratives_t[k]), 3)
            for k in indices
        ]

        fig2bis, ax = plt.subplots(1, figsize=(4, 2.5))
        for k in range(len(coefs)):
            real_mask = self.graph.operator.imaginaries[
                self.graph.operator.angular_order
            ]
            angles = coefs[k][self.graph.operator.angular_order][real_mask][:55]

            ax.plot(
                angles,
                marker=markers[k],
                linewidth=2,
                color=colors[k],
                # linestyle="solid",
                alpha=0.8,
                markersize=4,
                markeredgecolor="black",
                markeredgewidth=0.5,
                label=r"$\mathcal{S}_{\angle}$(" + labels[k] + rf")$={smoothness[k]}$",
            )

        # Add inset view
        from mpl_toolkits.axes_grid1.inset_locator import mark_inset

        # --------------------------------------------------
        # User-defined zoom region
        # --------------------------------------------------
        x1, x2 = 17.8, 19.2
        y1, y2 = 0.3345, 0.3355

        # --------------------------------------------------
        # User-defined inset placement
        # --------------------------------------------------
        inset_x = 0.5  # horizontal position in axes coordinates
        inset_y = 0.20  # vertical position in axes coordinates
        inset_width = 0.33
        inset_height = 0.28

        axins = ax.inset_axes(
            [inset_x, inset_y, inset_width, inset_height],
            transform=ax.transAxes,
        )

        # Plot inset data
        for k in range(len(coefs)):
            real_mask = self.graph.operator.imaginaries[
                self.graph.operator.angular_order
            ]

            angles = coefs[k][self.graph.operator.angular_order][real_mask][:55]

            axins.plot(
                angles,
                marker=markers[k],
                linewidth=1.5,
                color=colors[k],
                alpha=0.8,
                markersize=4,
                markeredgecolor="black",
                markeredgewidth=0.5,
            )

        # Zoomed limits
        axins.set_xlim(x1, x2)
        axins.set_ylim(y1, y2)

        # Styling
        axins.grid(True, linestyle="solid", linewidth=0.4)
        axins.tick_params(axis="both", which="major", labelsize=7)
        axins.yaxis.tick_right()
        axins.yaxis.set_label_position("right")

        for ticklabel in axins.get_xticklabels() + axins.get_yticklabels():
            ticklabel.set_fontname("Helvetica")

        # Connect inset to zoom region
        mark_inset(
            ax,
            axins,
            loc1=3,
            loc2=2,
            fc="none",
            ec="0.4",
            linewidth=0.8,
            linestyle="--",
        )

        ax.legend(prop={"size": 9, "family": "Helvetica"}, loc="upper right")
        ax.tick_params(axis="both", which="major", labelsize=self.fontsize)
        ax.set_ylabel("Magnitude", fontsize=self.fontsize, fontname="Helvetica")
        ax.set_xlabel(
            "Frequency (Argument ordering)",
            fontsize=self.fontsize,
            fontname="Helvetica",
        )

        for ticklabel in ax.get_xticklabels() + ax.get_yticklabels():
            ticklabel.set_fontname("Helvetica")
        ax.set_xlim(-2, 57)
        # ax.set_yscale("log")
        ax.grid(True, which="major", linestyle="solid", linewidth=0.5)
        if not self.verbose:
            plt.close()
        plt.show()

        return fig2, fig2bis

    def run_experiment3(self):
        # Plot 3: Heat Signal Evolution
        # Import necessary libraries
        import matplotlib.pyplot as plt
        import numpy as np

        # Import Gyraph components
        from gyraph.utils import smooth_1d

        fig3, ax = plt.subplots(1, 4, figsize=(8, 2))

        indices = [0, 100, 200, 400]
        # colors = ["black", "deeppink", "teal"]
        cmap = plt.get_cmap("GnBu")
        colors = [cmap(v) for v in np.linspace(0.4, 0.95, 4)]

        labels = [
            r"${\bf x}_0$",
            r"${\bf x^{\circ}}$",
            r"${\bf x^{\circ}}$",
            r"${\bf x^{\circ}}$",
        ]
        for k in range(4):
            ax[k].imshow(
                self.iteratives_h[indices[k]].real.reshape(self.length, self.length),
                cmap="gray",
                vmin=self.vmin,
                vmax=self.vmax,
            )
            for spine in ax[k].spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(colors[k])  # border color
                spine.set_linewidth(1)  # border thickness

            ax[k].set_xticks([])
            ax[k].set_yticks([])
            ax[k].set_xlabel(
                labels[k], fontsize=self.fontsize + 4, fontname="Helvetica"
            )

        fig3.tight_layout()

        coefs = [
            np.abs(self.graph.operator.GFT(self.iteratives_h[k]))
            / np.linalg.norm(np.abs(self.graph.operator.GFT(self.iteratives_h[k])))
            for k in indices
        ]
        smoothness = [
            np.round(self.graph.operator.radial_smoothness(self.iteratives_h[k]), 3)
            for k in indices
        ]

        fig3bis, ax = plt.subplots(1, figsize=(4, 2.5))
        for k in range(len(coefs)):
            ax.plot(
                smooth_1d(coefs[k], 10)[:150],
                label=r"$\mathcal{S}_{|\cdot|}$(" + labels[k] + rf")$={smoothness[k]}$",
                alpha=0.8,
                linewidth=2,
                # linestyle="solid",
                color=colors[k],
                # marker=markers[k],
                markeredgecolor="black",
                markersize=4,
                markeredgewidth=0.5,
            )

        ax.set_xlim(-5, 155)
        ax.legend(prop={"size": 9, "family": "Helvetica"})
        ax.tick_params(axis="both", which="major", labelsize=self.fontsize)
        for ticklabel in ax.get_xticklabels() + ax.get_yticklabels():
            ticklabel.set_fontname("Helvetica")
        ax.set_ylabel("Magnitude", fontsize=self.fontsize, fontname="Helvetica")
        ax.set_xlabel(
            "Frequency (Modulus ordering)", fontsize=self.fontsize, fontname="Helvetica"
        )

        ax.grid(True, which="major", linestyle="--", linewidth=0.5)
        if not self.verbose:
            plt.close()
        plt.show()

        return fig3, fig3bis

    def run_experiment4(self):
        from gyraph.utils.plot_mesh import plot_signal_on_regular_surface

        indices = [0, 200, 500]

        sigs = [self.iteratives_t2[indices[k]].real for k in range(3)]

        fig = plot_signal_on_regular_surface(
            X=self.graph_obj["X"],
            Y=self.graph_obj["Y"],
            Z=self.graph_obj["Z"],
            grid_size=int(np.sqrt(self.graph_obj["N"])),
            upsample=self.config["upsample_factor"],
            sigs=sigs,
            surface_type=self.surface_type,
            curve_scale=self.config["curve_scale"],
            parabola_scale=self.config["parabola_scale"],
            bump_scale=self.config["bump_scale"],
            labels=[f"Iteration {k*300}" for k in range(3)],
            smooth_sigma=0.6,
        )

        return fig

    def run_experiment5(self):
        """
        The phase the transport kernel gives to each graph frequency.

        The kernel is K = 1 - i*alpha*Im(lambda). It leaves the real part of
        every eigenvalue alone and moves only along the imaginary axis, so
        what it does to a frequency is a phase shift, and nothing else. How
        large that shift is depends only on the rotational part of the
        frequency, Im(lambda).
        """
        # Import necessary libraries
        import matplotlib.pyplot as plt

        alpha = self.config["advection_coefficient"]
        kernel = self.graph.operator.transport_kernel(alpha)

        phase = np.abs(np.degrees(np.angle(kernel)))

        with plt.rc_context(KERNEL_STYLE):
            fig, ax = plt.subplots(1, figsize=(3.6, 2.6), constrained_layout=True)

            ax.plot(
                phase[self.graph.operator.angular_order],
                color="gray",
                lw=1,
                ls="-",
                zorder=2,
                label=r"Phase response",
            )

            ax.axhline(0.0, color="black", lw=0.7, alpha=0.35, zorder=1)
            ax.axvline(0.0, color="black", lw=0.7, alpha=0.35, zorder=1)

            ax.set_xlabel(r"Frequency (Argument ordering)")
            ax.set_ylabel("phase shift (degrees)")
            ax.set_title(rf"Transport kernel with $\alpha={alpha}$")
            ax.grid(alpha=0.3, ls=":", lw=0.5, color="0.7")
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.legend(loc="upper right", frameon=False)

        if not self.verbose:
            plt.close()
        plt.show()

        return fig

    def run_experiment6(self):
        """
        How the size of the signal changes as each process runs.

        The two kernels pull in opposite directions. Diffusion is
        K = 1 - alpha*Re(lambda), which is below one on every frequency with a
        positive real part, so it drains the signal. Transport is
        K = 1 - i*alpha*Im(lambda), which sits on the line Re K = 1 and so has
        magnitude just above one, meaning it slowly feeds the signal instead.

        Colours follow the spectrum figures: the oranges of the transport
        panels and the blues of the diffusion ones.
        """
        # Import necessary libraries
        import matplotlib.pyplot as plt

        # The same two ramps the spectrum plots pick their colours from.
        transport_colour = plt.get_cmap("Oranges")(0.95)
        diffusion_colour = plt.get_cmap("GnBu")(0.95)

        processes = [
            ("Diffusion", self.iteratives_h, diffusion_colour, r"${\bf x}^{\circ}$"),
            ("Transport", self.iteratives_t, transport_colour, r"${\bf x}^{\uparrow}$"),
        ]

        fig, ax = plt.subplots(1, figsize=(4, 2.5))

        for name, iterates, colour, symbol in processes:
            norms = np.array([np.linalg.norm(signal) for signal in iterates])
            # `linestyle` is explicit: the "ieee" style this project loads
            # cycles it on every plot call that leaves it out, which would
            # make the second process dashed for no reason.
            ax.plot(
                norms / norms[0],  # against where each process started
                linewidth=2,
                linestyle="-",
                color=colour,
                alpha=0.8,
                label=rf"{name}  ({symbol})",
            )

        ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)

        ax.legend(prop={"size": 9, "family": "Helvetica"}, loc="center right")
        ax.tick_params(axis="both", which="major", labelsize=self.fontsize)
        ax.set_ylabel(
            r"$\|{\bf x}_t\| \,/\, \|{\bf x}_0\|$",
            fontsize=self.fontsize,
            fontname="Helvetica",
        )
        ax.set_xlabel(r"$t$", fontsize=self.fontsize, fontname="Helvetica")
        for ticklabel in ax.get_xticklabels() + ax.get_yticklabels():
            ticklabel.set_fontname("Helvetica")
        ax.grid(True, which="major", linestyle="solid", linewidth=0.5)
        fig.tight_layout()

        if self.logger is not None:
            for name, iterates, _, _ in processes:
                norms = np.array([np.linalg.norm(signal) for signal in iterates])
                self.logger.info(
                    f"  {name:10s} norm {norms[0]: .4f} -> {norms[-1]: .4f} "
                    f"over {len(norms) - 1} steps  "
                    f"({norms[-1] / norms[0]: .3f} of where it started)"
                )

        if not self.verbose:
            plt.close()
        plt.show()

        return fig


if __name__ == "__main__":
    run()
