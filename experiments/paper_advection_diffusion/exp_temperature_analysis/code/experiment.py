"""
Experiment: Advection-Diffusion on Real Geographical Temperature Data

This experiment demonstrates the use of advection-diffusion operators
for signal processing on directed graphs.
"""

import os
import json
from datetime import datetime

# Import necessary libraries
from copy import deepcopy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.ticker import FixedLocator, FixedFormatter, MaxNLocator
import seaborn as sns
from scipy.sparse.linalg import svds

# Get the directory of this script for relative paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(EXPERIMENT_DIR, "data")
RESULTS_DIR = os.path.join(EXPERIMENT_DIR, "results")

# Fixed look per filter, so a filter is recognisable across the experiments of
# this paper. The shared names use the same colours and markers as
# exp_graph_filter; the colours are from the Okabe-Ito colourblind-safe set.
# Paper-style rendering for the comparison figures.
SP_RC = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "axes.linewidth": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.0,
    "figure.titlesize": 10,
}

FILTER_STYLES = {
    "GSO-U": dict(color="#999999", marker="x"),  # undirected baseline
    "GSO": dict(color="#0072B2", marker="o"),  # blue
    "GD": dict(color="#56B4E9", marker="D"),  # sky blue
    "GA": dict(color="#CC79A7", marker="P"),  # reddish purple
    "GS": dict(color="#D55E00", marker="s"),  # vermillion
    "GR": dict(color="#009E73", marker="^"),  # bluish green
    "GSO-R": dict(color="#E69F00", marker="v"),  # orange, the rational filter
}

OVERWRITE_CONFIG = {
    5: {"optimization_params": {"lr": 0.1, "n_epochs": 1000}},
    6: {"optimization_params": {"lr": 0.1, "n_epochs": 1000}},
    7: {"optimization_params": {"lr": 0.05, "n_epochs": 2000}},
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
    from tqdm import tqdm
    from gyraph.utils import (
        load_json,
        configure_experiment_logging,
        set_library_log_levels,
    )

    # Set up logging
    logger = configure_experiment_logging(
        experiment_name="temperature_analysis",
        verbose=verbose,
        log_file=None
        if not save_results
        else os.path.join(RESULTS_DIR, "temperature_analysis.log"),
        results_dir=RESULTS_DIR if save_results else None,
    )

    # Suppress noisy libraries
    if not verbose:
        set_library_log_levels("ERROR")

    logger.info("=" * 60)
    logger.info("Experiment: Advection-Diffusion on Real Geographical Temperature Data")
    logger.info("=" * 60)

    # Configuration
    # Single window analyse current configuration
    config = load_json(os.path.join(EXPERIMENT_DIR, "config", "config.json"))

    if config["order"] in OVERWRITE_CONFIG:
        config.update(OVERWRITE_CONFIG[config["order"]])

    # Multiple time window analysis, on multiple generated graphs within the window
    # config = load_json(os.path.join(EXPERIMENT_DIR, "config", "config_mult.json"))

    logger.info(f"\nConfiguration: {config}")

    window_config = deepcopy(config)
    start_date = datetime.fromisoformat(config["start_date"])
    end_date = datetime.fromisoformat(config["end_date"])

    wind_window_size = datetime.fromisoformat(
        config["parameters_wind_choice"]["wind_window_size"]
    ) - datetime.fromisoformat("2000-01-01T00:00:00")

    n_windows = (end_date - start_date) // wind_window_size

    if config["mult_mode"]:
        for i in tqdm(
            range(int(n_windows)), desc="Parsing time windows", disable=not verbose
        ):
            cur_date = start_date + i * wind_window_size
            if os.path.exists(
                os.path.join(
                    DATA_DIR,
                    f"temperature_prediction_results_{cur_date.isoformat()}-{(cur_date + wind_window_size).isoformat()}.pkl",
                )
            ) and (not config["rerun_experiments"]):
                continue
            window_config["start_date"] = cur_date.isoformat()
            window_config["end_date"] = (cur_date + wind_window_size).isoformat()

            experiment = Experiments(
                config=window_config,
                verbose=verbose,
                get_data=True,
                logger=logger,
                recompute=recompute,
            )
            experiment.run_experiment1()

        experiment = Experiments(
            config=config,
            verbose=True,
            get_data=False,
            logger=logger,
            recompute=recompute,
        )
        fig4, fig5, fig6 = experiment.run_experiment2()
    else:
        experiment = Experiments(
            config=config,
            verbose=verbose,
            get_data=True,
            logger=logger,
            recompute=recompute,
        )
        # experiment.observe_signal() # For visualization of the signal evolution, can be commented out if not desired
        fig1, fig2, fig3, figs = experiment.run_experiment1()
        fig_dominance = experiment.run_experiment_dominance()

    results = {
        "config": config,
        "timestamp": datetime.now().isoformat(),
    }

    if save_results:
        from experiments.logging_utils import save_figures

        dominance_figure = [fig_dominance] if fig_dominance is not None else []
        dominance_name = ["dominance_bounds.png"] if fig_dominance is not None else []

        save_figures(
            figures=[fig1, fig2, fig3] + figs + dominance_figure,
            filenames=[
                "temperature_prediction_summary.png",
                "temperature_prediction_performance.png",
                "temperature_prediction_performance_over_time.png",
                "temperature_prediction_error_map_gs.png",
                "temperature_prediction_error_map_gr.png",
                # "temperature_prediction_error_map_gso_r.png",
            ]
            + dominance_name,
            results_dir=RESULTS_DIR,
            logger=logger,
            dpi=300,
        )

        if config["mult_mode"]:
            save_figures(
                figures=[fig4, fig5, fig6],
                filenames=[
                    "temperature_prediction_barplot.png",
                    "temperature_prediction_timecourse.png",
                    "temperature_prediction_diff_mse.png",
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
        self,
        config: dict,
        verbose: bool = True,
        get_data: bool = True,
        logger=None,
        recompute: bool = False,
    ):
        self.config = config
        self.verbose = verbose
        self.path_to_resources = "./data/"
        self.logger = logger
        self.recompute = recompute

        def create_dic_borne(N, S, W, E):
            dic = {"uly": N, "lry": S, "ulx": W, "lrx": E}
            return dic

        DOMAINS = {
            "NW": create_dic_borne(51.896, 46.25, -5.842, 2),
            "SE": create_dic_borne(46.25, 41.1, 2, 9.842),
        }
        # Coordinates of studied area boundaries
        lllat = DOMAINS[self.config["zone"]]["lry"]  # lower left latitude
        urlat = DOMAINS[self.config["zone"]]["uly"]  # upper right latitude
        lllon = DOMAINS[self.config["zone"]]["ulx"]  # lower left longitude
        urlon = DOMAINS[self.config["zone"]]["lrx"]  # upper right longitude
        self.extent = [lllon, urlon - 2, lllat + 1, urlat]

        if get_data:
            self.__get_data()

    def __get_data(self):
        import datetime
        import torch
        from scipy.ndimage import gaussian_filter
        from gyraph.graphs import Graph
        from gyraph.utils import load, circular_correlation, standardize

        infos = load(
            os.path.join(
                self.path_to_resources,
                "temperature_cotedazure_graph_data/",
                self.config["zone"] + self.config["day"] + "_windows",
                self.config["zone"]
                + self.config["day"]
                + f"_graphinfos_{self.config['start_date']}-{self.config['end_date']}.pkl",
            )
        )

        A = infos["adj"]
        if "adj_u" in infos:
            A_u = infos["adj_u"]
        self.pos_dict = infos["position"]
        t = infos["temperature"]
        self.windd = infos["windd"]
        self.winfd = infos["winfd"]
        self.mean_directions = infos["mean_directions"]
        # interleave the time series
        interleave = self.config["prediction_params"]["interleave"]

        self.graph = Graph(adj_matrix=A, pos=self.pos_dict, debug=self.verbose)
        if "adj_u" in infos:
            self.graph_u = Graph(adj_matrix=A_u, pos=self.pos_dict, debug=self.verbose)
            # self.graph_u.set_operator("laplacian", normalize="left")
            self.graph_u.set_operator("laplacian")
        try:
            # self.graph.set_operator("advection_diffusion", normalize="left")
            self.graph.set_operator("advection_diffusion")
        except Exception:
            self.graph = None  # in case graph operator cannot be set

        tdm = (t - t.mean(axis=0)) / t.std(axis=0)

        # temporal Gaussian smoothing along the time axis (axis=1)
        temporal_sigma = self.config["prediction_params"][
            "temporal_window_size"
        ]  # in time-sample units;
        tm = gaussian_filter(tdm, sigma=(0, temporal_sigma), mode="reflect")

        # Compute wind-graph alignment over time
        weak_wind_mask = (
            self.winfd.mean(axis=1) < 1
        )  # 1 is an arbitrary threshold for weak wind i.e close to 0 wind
        wind_graph_alignment = np.array(
            [
                circular_correlation(
                    self.windd[~weak_wind_mask, k],
                    self.mean_directions[~weak_wind_mask],
                    weights=self.winfd[~weak_wind_mask, k],
                )
                for k in range(self.windd.shape[1])
            ]
        )
        wind_graph_strength = standardize(self.winfd.mean(axis=0))

        threshold = self.config["wind_alignment_threshold"]
        exact_thresh = np.quantile(wind_graph_alignment, threshold)
        _, ax = plt.subplots(1, 1, figsize=(6, 2))
        ax.plot(wind_graph_alignment, label="Wind-graph alignment", color="blue")
        ax.plot(wind_graph_strength, label="Mean wind speed", color="orange")
        ax.set_title("Wind-Graph Alignment over Time")
        ax.set_xlabel("Time Index")
        ax.axhline(
            y=exact_thresh,
            color="r",
            linestyle="--",
            label=f"Quantile Threshold ({threshold})",
        )
        ax.set_ylabel("Correlation")
        ax.legend()
        if not self.verbose:
            plt.close()
        plt.show()

        # Choose window of wind alignment with high correlation
        good_bool = (wind_graph_alignment >= exact_thresh) & (
            wind_graph_strength >= 0.0
        )
        good_indices = np.where(good_bool)[0]

        good_XY = np.array(
            [
                (f - interleave, f)
                for f in good_indices
                if ((f - interleave) in good_indices) and (f in good_indices)
            ]
        )

        # dates
        raw_dates = np.asarray(infos["dates"])[
            good_XY[:, 1]
        ]  # original values (assumed seconds)
        self.dates_hm = [datetime.timedelta(seconds=raw_day) for raw_day in raw_dates]

        tm_X = tm[:, good_XY[:, 0]].copy()
        tm_Y = tm[:, good_XY[:, 1]].copy()

        self.nbtime = tm.shape[1]

        # Example usage: spatially smooth the normalized temperature timecourses (tm)
        # choose radius ~ 0.5 - 0.8 depending on station density
        self.tm_spatial_smooth_X = self.smooth_spatial(
            tm_X,
            self.pos_dict,
            radius=self.config["prediction_params"]["spatial_window_size"],
            sigma=0.3,
            method="gaussian",
        )
        self.tm_spatial_smooth_Y = self.smooth_spatial(
            tm_Y,
            self.pos_dict,
            radius=self.config["prediction_params"]["spatial_window_size"],
            sigma=0.3,
            method="gaussian",
        )
        # Prepare data for experiment 2
        self.X = torch.from_numpy(self.tm_spatial_smooth_X.astype(np.float32))  # (N, T)
        self.Y = torch.from_numpy(self.tm_spatial_smooth_Y.astype(np.float32))  # (N, T)

    def observe_signal(self):
        if self.verbose:
            self.logger.info("Plotting temperature evolution...")
            # Matplotlib slider (visible in non-notebook contexts) updating a single map plot.
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            pos = np.asarray(self.pos_dict)
            lats = pos[:, 0]
            lons = pos[:, 1]

            initial_idx = 0
            vmin0 = np.nanmin(self.tm_spatial_smooth)
            vmax0 = np.nanmax(self.tm_spatial_smooth)

            fig, ax = plt.subplots(
                1, 1, figsize=(6, 5), subplot_kw={"projection": ccrs.PlateCarree()}
            )
            sc = ax.scatter(
                lons,
                lats,
                c=self.tm_spatial_smooth[:, initial_idx],
                cmap="jet",
                vmin=vmin0,
                vmax=vmax0,
                edgecolors="k",
                linewidth=0.5,
            )
            ax.coastlines(resolution="10m", linewidth=1)
            ax.add_feature(cfeature.BORDERS.with_scale("10m"))
            ax.set_extent(self.extent)
            cbar = fig.colorbar(
                sc, ax=ax, orientation="vertical", fraction=0.04, pad=0.03
            )
            cbar.set_label("Temperature (normalized)")

            # Slider axis: place it under the map
            slider_ax = fig.add_axes([0.18, 0.03, 0.64, 0.03])
            slider = Slider(
                slider_ax,
                "time idx",
                valmin=0,
                valmax=max(0, self.nbtime - 1),
                valinit=initial_idx,
                valstep=1,
            )

            def _on_slider(val):
                idx = int(val)
                sc.set_array(self.tm_spatial_smooth[:, idx])
                # ensure color limits remain fixed
                sc.set_clim(vmin0, vmax0)
                fig.canvas.draw_idle()

            slider.on_changed(_on_slider)

            plt.show()

    def run_experiment_dominance(self):
        """
        The spectrum of the temperature graph with the advection/diffusion
        boundaries drawn on it.

        Each boundary is one way of deciding how much rotation an eigenvector
        needs before it counts as advection dominated, and none of them is a
        number typed into the config: they are read off the eigenvalues, off
        the operator's two halves, or off how directed the edges are.

        On this graph the readings disagree sharply. The wind-derived edges
        are strongly directed, yet the operator is far from normal, so much of
        that asymmetry never reaches the eigenvalues. The matrix-norm and
        directionality bounds therefore sit above every eigenvector, while the
        bound read off the eigenvalues still splits the spectrum.
        """
        # Import necessary libraries
        import matplotlib.pyplot as plt

        # Import Gyraph components
        from gyraph.utils import plot_dominance_spectrum

        if self.graph is None:
            if self.logger is not None:
                self.logger.info("\nNo advection-diffusion operator, skipping.")
            return None

        methods = self.config.get(
            "dominance_bounds",
            ["spectrum", "operator", "operator_z", "directionality", "edge_count"],
        )
        fig = plot_dominance_spectrum(
            self.graph,
            methods=methods,
            split_by=self.config.get("dominance_method", "spectrum"),
            title="Temperature graph spectrum and the advection/diffusion bounds",
            figsize=(5.2, 3.4),
            fontsize=self.fontsize if hasattr(self, "fontsize") else 8,
        )

        if self.logger is not None:
            self.logger.info("\nAdvection/diffusion bounds:")
            for method in methods:
                threshold = self.graph.operator.dominance_threshold(method)
                kept = int(self.graph.operator.process_dominance(method).sum())
                self.logger.info(
                    f"  {method} threshold {threshold: .4f} -> "
                    f"{kept} of {self.graph.N} advection dominated"
                )

        if not self.verbose:
            plt.close()
        plt.show()

        return fig

    def filter_bases(self, order: int):
        """
        One basis of matrices per filter.

        A filter here is nothing more than a list of matrices: the training
        below learns one number per matrix and adds them up. Each list holds
        the successive powers of an operator, so a filter with `order`
        matrices spans the polynomials of degree below `order` in that
        operator.

        Returns
        -------
        dict mapping a filter name to its list of matrices.
        """
        # Import Gyraph components
        from gyraph.filters import PolynomialFilter, DualPolynomialFilter

        # GA and GD only have one operator each to build on, so two matrices
        small_order = 2

        bases = {}
        if self.graph_u is not None:
            bases["GSO-U"] = PolynomialFilter(self.graph_u, order=order).powers_of_M
        bases["GSO"] = PolynomialFilter(self.graph, order=order).powers_of_M
        bases["GD"] = DualPolynomialFilter(
            self.graph, order=small_order, filter_type="GD"
        ).powers_of_D
        bases["GA"] = DualPolynomialFilter(
            self.graph, order=small_order, filter_type="GA"
        ).powers_of_A

        # GS is built on two operators at once, so it carries twice as many
        # matrices as the others.
        gagd = DualPolynomialFilter(
            self.graph,
            order=order // 2 if order % 2 == 0 else order // 2 + 1,
            filter_type="GAGD",
        )
        bases["GS"] = gagd.powers_of_P + gagd.powers_of_Q
        bases["GR"] = DualPolynomialFilter(
            self.graph, order=order, filter_type="GQAD"
        ).powers_of_R

        return bases

    def run_experiment1(self):
        from gyraph.utils import save

        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        self.logger.info(
            "\nExperiment 1: Temperature prediction with advection-diffusion operator -- reporting some metrics"
        )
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

        self.logger.info(
            "Predicting future temperature values using advection-diffusion operator"
        )
        order = self.config["order"]
        if self.graph is None:
            return None

        lr = self.config["optimization_params"]["lr"]
        n_epochs = self.config["optimization_params"]["n_epochs"]

        # Fit every filter to the same task: predict the next temperature map
        # from the current one. `results` holds, per filter, the coefficients
        # it learned, its error over time, its training curve, its prediction
        # and its peak signal-to-noise ratio.
        results = {}
        for name, basis in self.filter_bases(order).items():
            self.logger.info(f"  fitting {name} ({len(basis)} coefficients)")
            coefs, rel_err, losses, pred, psnr = self.train_polynomial_filter(
                basis, self.X, self.Y, n_epochs=n_epochs, lr=lr
            )
            results[name] = dict(
                coefs=coefs, rel_err=rel_err, losses=losses, pred=pred, psnr=psnr
            )

        # The ARMA filter is a ratio of two polynomials rather than a single
        # one, so it is fitted by its own routine. It is given the same number
        # of coefficients as the filters above.
        self.logger.info(f"  fitting GSO-R ({order} coefficients)")
        # (its own step size and epoch count, see train_arma_filter)
        coefs, rel_err, losses, pred, psnr = self.train_arma_filter(
            order // 2 if order % 2 == 0 else order // 2 + 1,
            self.X,
            self.Y,
            n_epochs=n_epochs,
            lr=lr,
        )
        results["GSO-R"] = dict(
            coefs=coefs, rel_err=rel_err, losses=losses, pred=pred, psnr=psnr
        )

        # Everything below reads the filters in this order, and each one keeps
        # the colour and marker it has in the other experiments.
        gso_labels = list(results)
        colors = [FILTER_STYLES[name]["color"] for name in gso_labels]
        markers = [FILTER_STYLES[name]["marker"] for name in gso_labels]
        node_dsets = [results[name]["psnr"] for name in gso_labels]
        node_lsets = [results[name]["losses"] for name in gso_labels]

        # The three filters the later panels single out.
        GSO_rel_err = results["GSO"]["rel_err"]
        # GSO_pred = results["GSO"]["pred"]
        # GAGD_rel_err, GAGD_pred = results["GS"]["rel_err"], results["GS"]["pred"]
        # GQAD_rel_err, GQAD_pred = results["GR"]["rel_err"], results["GR"]["pred"]

        markersize = 2

        fig, ax = plt.subplots(2, 2, figsize=(4.5, 3))

        for i, (d, m) in enumerate(zip(node_lsets, gso_labels)):
            ax[0, 0].plot(d, label=m, color=colors[i])

        ax[0, 0].set_title("Optimization Losses")
        ax[0, 0].set_xlabel("Epoch")
        ax[0, 0].set_ylabel("MSE Loss")
        ax[0, 0].set_yscale("log")
        ax[0, 0].set_xscale("log")
        ax[0, 0].grid(alpha=0.3)

        # prettier time axis: use integer x and show a limited number of nicely rotated hh:mm labels
        x = np.arange(len(GSO_rel_err))
        labels = self.dates_hm[: len(x)]

        step = max(1, len(labels) // 10)  # ~10 ticks
        for i, (d, m) in enumerate(zip(node_dsets, gso_labels)):
            ax[0, 1].plot(
                x,
                d,
                label=m,
                color=colors[i],
                markersize=markersize,
                markeredgecolor="black",
                marker=markers[i],
                markeredgewidth=0.2,
            )

        ax[0, 1].set_xticks(x[::step])
        ax[0, 1].set_xticklabels(labels[::step], rotation=45, ha="right")
        ax[0, 1].grid(alpha=0.3)
        ax[0, 1].set_title("PSNR per Timepoint")
        ax[0, 1].set_xlabel("Timepoint")
        ax[0, 1].set_ylabel("PSNR (dB)")
        ax[0, 1].set_yscale("log")

        # Plot mean ± std as a shaded box with mean marker
        means = np.nanmean(node_dsets, axis=1)
        stds = np.nanstd(node_dsets, axis=1)
        x_pos = np.arange(len(means))
        box_width = 0.2
        for xi, mu, sigma, c in zip(x_pos, means, stds, colors):
            # box from (mu - sigma) to (mu + sigma)
            ax[1, 1].add_patch(
                plt.Rectangle(
                    (xi - box_width / 2, mu - sigma / 4),
                    box_width,
                    sigma / 2,
                    color=c,
                    alpha=0.2,
                    edgecolor="black",
                    linewidth=0.8,
                )
            )
            # mean marker
            ax[1, 1].plot(xi, mu, "o", color=c, markeredgecolor="black", markersize=2)
            offset = (abs(mu) + 1e-12) * 0.02
            ax[1, 1].text(
                xi,
                mu + offset,
                f"{mu: .3f}",
                ha="center",
                va="bottom",
                fontweight="bold",
                color="black",
                fontsize=3.6,
            )
        ax[1, 1].set_xticks(x_pos)
        ax[1, 1].set_xticklabels(gso_labels)
        ax[1, 1].set_ylim(min(means - stds / 3), max(means + stds / 3))

        ax[1, 1].set_xticklabels(gso_labels)
        ax[1, 1].set_title("PSNR distribution")
        ax[1, 1].set_ylabel("PSNR (dB)")
        ax[1, 1].grid(alpha=0.3)

        # The coefficients each filter learned. GS is built on two operators
        # at once, so its coefficients are shown as two separate curves.
        coefficient_curves = []
        for name in gso_labels:
            coefs = results[name]["coefs"]
            if name == "GS":
                coefficient_curves.append(("GS (D)", coefs[:order], name))
                coefficient_curves.append(("GS (A)", coefs[order:], name))
            else:
                coefficient_curves.append((name, coefs, name))

        xlabels = [r"$(\ \cdot\ )^{}$".format(i) for i in range(order)]
        poly_coefs = [
            coef for _, coef, _ in coefficient_curves
        ]  # kept for the saved results
        for label, coef, style_name in coefficient_curves:
            ax[1, 0].plot(
                np.abs(coef),
                label=label,
                color=FILTER_STYLES[style_name]["color"],
                marker=FILTER_STYLES[style_name]["marker"],
                markersize=markersize,
                markeredgecolor="black",
                markeredgewidth=0.2,
            )
        ax[1, 0].grid(alpha=0.3)
        ax[1, 0].set_yscale("log")
        ax[1, 0].legend(ncol=4, loc=(0, 1.02))
        locs = np.arange(len(xlabels))
        ax[1, 0].xaxis.set_major_locator(FixedLocator(locs))
        ax[1, 0].xaxis.set_major_formatter(FixedFormatter(xlabels))
        ax[1, 0].set_xticks(locs)
        ax[1, 0].set_xlabel("Coefficient index")
        ax[1, 0].set_ylabel("Coefficient magnitude")

        fig.tight_layout()
        if not self.verbose:
            plt.close()
        plt.show()

        fig2, ax = plt.subplots(1, figsize=(6, 2))

        markers = [None] * len(
            gso_labels
        )  # cleaner look; set to the markers above if wanted
        markersize = 2

        # prettier time axis: use integer x and show a limited number of nicely rotated hh:mm labels
        x = np.arange(len(GSO_rel_err))
        labels = self.dates_hm[: len(x)]
        self.logger.info(
            f"Plotting {len(d)} timepoints with step {step} for better readability."
        )
        step = max(1, len(labels) // 10)  # ~10 ticks
        for i, (d, m) in enumerate(zip(node_dsets, gso_labels)):
            ax.plot(
                x,
                d,
                label=m,
                color=colors[i],
                markersize=markersize,
                markeredgecolor="black",
                marker=markers[i],
                markeredgewidth=0.2,
            )

        ax.set_xticks(x[::step])
        ax.set_xticklabels(labels[::step], rotation=45, ha="right")
        ax.grid(alpha=0.3)
        ax.set_title("PSNR per Timepoint")
        ax.set_xlabel("Timepoint")
        ax.set_ylabel("PSNR (dB)")
        ax.set_yscale("log")
        fig2.tight_layout()
        if not self.verbose:
            plt.close()
        plt.show()

        # ── PSNR gain against GSO ────────────────────────────────────────
        # Every filter is scored by how much better than GSO it is, timepoint
        # by timepoint. Zero means "no better than GSO", so the zero line is
        # the reference the whole figure is read against.
        reference = "GSO"
        reference_label = "GSO-P"  # the plain polynomial filter, in the figures
        gains = {
            name: results[name]["psnr"] - results[reference]["psnr"]
            for name in gso_labels
            if name != reference
        }

        tests = self.paired_tests(gains)
        self.logger.info(
            f"\nPaired Wilcoxon signed-rank test against {reference_label} "
            f"(n = {tests[next(iter(tests))]['n']} timepoints, Bonferroni corrected): "
        )
        for name, t in tests.items():
            self.logger.info(
                f"  {name:7s} median gain {t['median']:+.3f} dB   "
                f"p = {t['p']: .2e}   corrected p = {t['p_corrected']: .2e}   {t['stars']}"
            )

        with plt.rc_context(SP_RC):
            fig3, (ax_box, ax_density) = plt.subplots(
                1,
                2,
                figsize=(6.2, 2.5),
                sharey=True,
                gridspec_kw={"width_ratios": [4.5, 1], "wspace": 0.04},
                constrained_layout=True,
            )

            whisker_tops = {}

            for position, (name, gain) in enumerate(gains.items(), start=1):
                color = FILTER_STYLES[name]["color"]
                whisker_tops[name] = float(np.nanpercentile(gain, 90))
                ax_box.boxplot(
                    gain,
                    positions=[position],
                    widths=0.3,
                    patch_artist=True,
                    whis=[10, 90],
                    showfliers=False,
                    boxprops=dict(
                        facecolor=color, edgecolor=color, alpha=0.35, linewidth=0.9
                    ),
                    medianprops=dict(color="black", linewidth=1.1),
                    whiskerprops=dict(color=color, linewidth=0.9),
                    capprops=dict(color=color, linewidth=0.9),
                    showmeans=False,  # True
                    meanprops=dict(
                        marker=FILTER_STYLES[name]["marker"],
                        markerfacecolor="white",
                        markeredgecolor=color,
                        markeredgewidth=1.0,
                        markersize=4,
                    ),
                )

                # The same numbers as a density, so the shape of the
                # distribution is visible and not just its quartiles. The
                # bandwidth is kept small on purpose: enough smoothing to read
                # the curve, not so much that separate clusters of timepoints
                # are blurred into one bump.
                inner = gain[
                    (gain > np.nanpercentile(gain, 1))
                    & (gain < np.nanpercentile(gain, 99))
                ]
                sns.kdeplot(
                    y=inner,
                    ax=ax_density,
                    color=color,
                    fill=True,
                    alpha=0.18,
                    linewidth=0.9,
                    linestyle="-",
                    bw_adjust=0.3,
                )

            for ax in (ax_box, ax_density):
                ax.axhline(
                    0.0,
                    color="black",
                    linewidth=0.9,
                    linestyle="--",
                    alpha=0.7,
                    zorder=1,
                )
                ax.grid(alpha=0.3, linestyle=":", linewidth=0.5, color="0.7")
                ax.set_axisbelow(True)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)

            # The filters are named on the axis, with their mean gain, and the
            # names are coloured to match the densities on the right.
            ax_box.set_xticks(np.arange(1, len(gains) + 1))
            # Dropping the equals sign, and giving this panel the greater
            # share of the width, keeps neighbouring labels apart at this font
            # size; with "mu = +0.00" they ran into each other.
            ax_box.set_xticklabels(
                [
                    rf"{name}" "\n" rf"{np.nanmean(gain):+.2f}"
                    for name, gain in gains.items()
                ]
            )
            for tick, name in zip(ax_box.get_xticklabels(), gains):
                tick.set_color(FILTER_STYLES[name]["color"])
            # The reference is drawn as the zero line rather than as a box,
            # so it is named at the left end of that line. The axis starts a
            # little before the first box to leave the label room of its own.
            ax_box.set_xlim(0.0, len(gains) + 0.6)
            ax_box.set_ylabel(rf"PSNR gain over {reference_label} (dB)")
            ax_box.annotate(
                reference_label,
                xy=(0.05, 0.0),
                va="center",
                ha="left",
                fontsize=8,
                color="0.35",
                bbox=dict(
                    boxstyle="round,pad=0.18",
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.9,
                ),
            )

            # What the test says, sitting just above each box's whisker, and
            # a little headroom above the tallest of them so none of the
            # markers crowds the top of the frame.
            low, high = ax_box.get_ylim()
            offset = 0.035 * (high - low)
            for position, name in enumerate(gains, start=1):
                ax_box.annotate(
                    tests[name]["stars"],
                    xy=(position, whisker_tops[name] + offset),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=FILTER_STYLES[name]["color"],
                )
            ax_box.set_ylim(low, max(high, max(whisker_tops.values()) + 5 * offset))

            ax_density.set_xlabel("Density")
            ax_density.xaxis.set_major_locator(MaxNLocator(nbins=3))
            ax_density.tick_params(axis="y", left=False)
            ax_density.set_ylabel("")

            # fig3.suptitle(
            #     f"Prediction quality relative to {reference_label}\n"
            #     rf"(Wilcoxon signed-rank vs {reference_label}: "
            #     r"*** $p<0.001$, ** $p<0.01$, * $p<0.05$)"
            # )

        if not self.verbose:
            plt.close()
        plt.show()

        pos = np.asarray(self.pos_dict)
        lats = pos[:, 0]
        lons = pos[:, 1]
        # One map per filter, against GSO as the reference: at the timepoint
        # where that filter beats GSO by the widest margin, how much better it
        # is at each node. Positive means the filter is closer to the truth
        # there than GSO is.
        x = np.arange(len(GSO_rel_err))
        reference = "GSO"
        # compared = [name for name in ("GS", "GR", "GSO-R") if name in results]
        compared = [name for name in ("GS", "GR") if name in results]
        truth = self.Y.numpy()

        def node_error(name, timepoint):
            prediction = results[name]["pred"][:, timepoint]
            return (prediction - truth[:, timepoint]) / np.nanmax(truth[:, timepoint])

        signals_to_plot, labels = [], []
        for name in compared:
            gap = np.array(results[reference]["rel_err"]) - np.array(
                results[name]["rel_err"]
            )
            widest = int(np.argmax(gap))
            signals_to_plot.append(
                np.abs(node_error(reference, widest)) - np.abs(node_error(name, widest))
            )
            labels.append(f"{name} Performance")

        vmax0 = (
            np.array(np.abs(signals_to_plot)).max() * 0.9
        )  # tune factor for better color contrast
        vmin0 = -vmax0

        # Plotting the error maps for GSO and GQ-AD at the timepoint of maximum difference
        figs = []
        for k in range(len(signals_to_plot)):
            fig_bis = plt.figure(figsize=(2.5, 1.3))
            # Select projection
            ax_graph = plt.axes(projection=ccrs.PlateCarree())
            # cmap = plt.get_cmap("")

            ax_graph.scatter(
                lons,
                lats,
                s=7.5,
                c=signals_to_plot[k],
                cmap="RdGy_r",
                vmin=vmin0,
                vmax=vmax0,
                edgecolors="k",
                linewidth=0.5,
            )
            ax_graph.coastlines(resolution="10m", linewidth=1)
            ax_graph.add_feature(cfeature.BORDERS.with_scale("10m"))
            # Show only the area we defined
            ax_graph.set_extent(self.extent)

            if k == len(signals_to_plot) - 1:
                cbar = fig_bis.colorbar(
                    ax_graph.collections[0], ax=ax_graph, fraction=0.046, pad=0.04
                )
                cbar.set_label("Gain", fontsize=6, family="Helvetica", rotation=270)

            fig_bis.tight_layout()
            figs.append(fig_bis)

            if not self.verbose:
                plt.close()
            plt.show()

        # Saving data for possible later analysis
        self.logger.info(f"Saving results to {DATA_DIR}...")
        save(
            os.path.join(
                DATA_DIR,
                f"temperature_prediction_results_{self.config['start_date']}-{self.config['end_date']}.pkl",
            ),
            (
                node_dsets,
                node_lsets,
                self.dates_hm[: len(x)],
                poly_coefs,
                self.windd,
                gso_labels,  # so the next experiment knows which row is which filter
            ),
        )

        return fig, fig2, fig3, figs

    def run_experiment2(self):
        from gyraph.utils import load

        # Analyze generated results across windows
        start_date = datetime.fromisoformat(self.config["start_date"])
        end_date = datetime.fromisoformat(self.config["end_date"])

        wind_window_size = datetime.fromisoformat(
            self.config["parameters_wind_choice"]["wind_window_size"]
        ) - datetime.fromisoformat("2000-01-01T00:00:00")

        n_windows = (end_date - start_date) // wind_window_size

        node_dsets_all = []
        node_lsets_all = []
        dates_all = []
        coefs_all = []
        windds_all = []
        for i in range(int(n_windows)):
            cur_date = start_date + i * wind_window_size
            cur_date.isoformat()
            saved = load(
                os.path.join(
                    DATA_DIR,
                    f"temperature_prediction_results_{cur_date.isoformat()}-{(cur_date + wind_window_size).isoformat()}.pkl",
                )
            )
            node_dsets, node_lsets, dates, coefs, windd = saved[:5]
            node_dsets_all.append(node_dsets)
            node_lsets_all.append(node_lsets)
            if i == 0:
                dates_all.extend(dates)
            else:
                # adjust dates to global timeline
                dates_all.extend([d + dates_all[-1] for d in dates])
            coefs_all.append(coefs)
            windds_all.append(windd.std(axis=1).mean())

        # Aggregate results and plot
        node_dsets = np.concatenate(node_dsets_all, axis=1)

        # Older result files stopped at `windd`; newer ones also remember which
        # filter each row belongs to. Fall back to the filters in their usual
        # order, trimmed to however many rows were actually saved.
        if len(saved) > 5:
            filter_names = list(saved[5])
        else:
            filter_names = list(FILTER_STYLES)[: node_dsets.shape[0]]
        filter_colors = [FILTER_STYLES[name]["color"] for name in filter_names]
        filter_markers = [FILTER_STYLES[name]["marker"] for name in filter_names]
        means_node = [np.nanmean(d) for d in node_dsets]
        # wind_direction_variability = np.array(windds_all) / 360.

        fig1, ax = plt.subplots(1, figsize=(2, 2))

        for i, (d, m) in enumerate(zip(node_dsets, means_node)):
            ym = np.nanmean(d) if len(d) else 0.0
            offset = (abs(ym) + 1e-12) * 0.01
            ax.text(
                i,
                ym + offset,
                f"{m: .4f}",
                ha="center",
                va="bottom",
                fontweight="bold",
                color="black",
            )
        sns.boxplot(
            data=node_dsets.T,
            palette=filter_colors,
            ax=ax,
            showfliers=False,
            whis=1,
            meanline=True,
            showmeans=True,
        )
        ax.set_xticklabels(filter_names)
        ax.set_title("Node-domain MSE distribution")
        ax.set_ylabel("Relative error")
        plt.tight_layout()
        if not self.verbose:
            plt.close()
        plt.show()

        fig2, ax = plt.subplots(1, figsize=(7, 3))

        for i, (d, m) in enumerate(zip(node_dsets, filter_names)):
            ax.plot(
                d,
                label=m,
                color=filter_colors[i],
                markeredgecolor="black",
                marker=filter_markers[i],
                markeredgewidth=0.2,
                markersize=3,
                alpha=0.5,
            )
        ax.set_ylabel("MSE (rel.)")

        # ax.plot(np.linspace(0, node_dsets.shape[1], len(wind_direction_variability)), wind_direction_variability, label="Wind dir. var. (norm.)", color="black", linewidth=2)

        x = np.arange(node_dsets.shape[1])
        labels = dates_all

        step = max(1, len(labels) // 10)  # ~10 ticks
        ax.set_xticks(x[::step])
        ax.set_xticklabels(labels[::step], rotation=45, ha="right")
        ax.grid(alpha=0.3)

        ax.set_title("Node-domain MSE distribution")
        ax.set_ylabel("Relative error")
        ax.legend()
        ax.set_yscale("log")
        plt.tight_layout()
        if not self.verbose:
            plt.close()
        plt.show()

        fig3, ax = plt.subplots(1, figsize=(4, 2))
        for kidx, k in enumerate([0, 1, 3, 4]):
            sns.kdeplot(
                node_dsets[2] - node_dsets[k],
                alpha=0.5,
                color=["red", "blue", "orange", "purple"][kidx],
                ax=ax,
            )
            # overlay histogram of the same differences
            diff = node_dsets[2] - node_dsets[k]
            ax.hist(
                diff,
                bins=10,
                density=True,
                alpha=0.25,
                color=["red", "blue", "orange", "purple"][kidx],
                edgecolor="k",
                linewidth=0.3,
            )
            ax.axvline(
                np.median(node_dsets[2] - node_dsets[k]),
                linestyle="--",
                label=f"GQAD - {['GSO', 'GAGD', 'GA', 'GD'][kidx]} {np.median(node_dsets[2] - node_dsets[k]): .4f}",
                color=["red", "blue", "orange", "purple"][kidx],
            )
        ax.legend()
        ax.set_title("Histogram of Node-domain MSE Differences")
        ax.set_xlabel("MSE Difference")
        ax.set_ylabel("Density")
        plt.tight_layout()

        if not self.verbose:
            plt.close()
        plt.show()

        return fig1, fig2, fig3

    @staticmethod
    def paired_tests(gains):
        """
        Is each filter really better than the reference, or is the gain noise?

        The filters are all scored on the same timepoints, so the comparison
        is paired: for every timepoint we have one gain in dB, and the
        question is whether those gains are centred on zero. The Wilcoxon
        signed-rank test asks exactly that without assuming the gains are
        normally distributed, which they are not.

        Six filters are tested against the same reference, so six chances to
        see a small p-value by luck; the Bonferroni correction multiplies each
        p-value by six to pay for them.

        Parameters
        ----------
        gains : dict
            Filter name -> array of per-timepoint gains in dB.

        Returns
        -------
        dict mapping the filter name to its median gain, raw p-value,
        corrected p-value and a star rating.
        """
        # Import necessary libraries
        from scipy.stats import wilcoxon

        def stars(p):
            return (
                "***"
                if p < 0.001
                else "**"
                if p < 0.01
                else "*"
                if p < 0.05
                else "n.s."
            )

        tests = {}
        for name, gain in gains.items():
            gain = np.asarray(gain, dtype=float)
            gain = gain[np.isfinite(gain)]
            if np.allclose(gain, 0.0):  # identical to the reference, nothing to test
                tests[name] = dict(
                    median=0.0, p=1.0, p_corrected=1.0, stars="n.s.", n=len(gain)
                )
                continue
            _, p = wilcoxon(gain)
            corrected = min(p * len(gains), 1.0)
            tests[name] = dict(
                median=float(np.median(gain)),
                p=float(p),
                p_corrected=float(corrected),
                stars=stars(corrected),
                n=len(gain),
            )
        return tests

    def train_arma_filter(self, order, X, Y, n_epochs=1000, lr=1e-2):
        """
        Fit an ARMA graph filter to predict Y from X.

        Where the filters above are a weighted sum of matrices, an ARMA filter
        is a *ratio* of two such sums,

            y = (a_0 I + a_1 M + ... + a_P M^P)^-1 (b_0 I + ... + b_Q M^Q) x,

        which lets it follow a sharp frequency response with far fewer
        coefficients. Multiplying both halves by the same number leaves the
        filter unchanged, so a_0 is fixed to one and the remaining
        P + (Q + 1) = `order` numbers are learned, the same budget the other
        filters get.

        The output is not obtained by building the ratio, but by solving the
        linear system (sum a_p M^p) y = (sum b_q M^q) x at every step.

        Returns the same five things as `train_polynomial_filter`.
        """
        # Import necessary libraries
        import torch

        # Import Gyraph components
        from gyraph.utils import peak_snr
        from gyraph.filters import ARMAFilter

        # Split the budget between the two halves, as ARMAFilter would.
        denominator_order, numerator_order = ARMAFilter(
            self.graph, order=order - 1
        ).orders()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        shift = torch.from_numpy(
            np.asarray(self.graph.operator.M, dtype=np.float32)
        ).to(device)
        identity = torch.eye(shift.shape[0], dtype=torch.float32, device=device)

        # Powers of the operator, each one the previous times the operator.
        powers = [identity]
        for _ in range(max(denominator_order, numerator_order)):
            powers.append(powers[-1] @ shift)

        X_device, Y_device = X.to(device), Y.to(device)

        # a_0 is fixed to one, so only a_1 ... a_P are learned. The
        # denominator starts at the identity, which makes the filter an
        # ordinary polynomial one to begin with, and the numerator starts at
        # the least squares fit of that polynomial filter. The fit is exact
        # and costs one solve, so the training starts from the best filter of
        # this degree without a denominator and can only improve on it.
        a_free = torch.nn.Parameter(
            torch.zeros(denominator_order, dtype=torch.float32, device=device)
        )
        basis = (
            torch.stack([powers[q] @ X_device for q in range(numerator_order + 1)])
            .reshape(numerator_order + 1, -1)
            .T
        )
        start = torch.linalg.lstsq(basis, Y_device.reshape(-1, 1)).solution.flatten()
        b = torch.nn.Parameter(start.clone())

        # The denominator acts through a matrix solve, so its gradients are on
        # a different scale from the numerator's and it settles more slowly
        # than the filters above do. It therefore gets a smaller step and more
        # of them; both can be set in the config. The polynomial filters are
        # flat well before their thousand epochs, so this only lets ARMA reach
        # the same converged state, it does not give it a larger filter.
        arma_lr = self.config["optimization_params"].get("arma_lr", lr / 3.0)
        arma_epochs = self.config["optimization_params"].get(
            "arma_n_epochs", 3 * n_epochs
        )

        optimizer = torch.optim.AdamW([a_free, b], lr=arma_lr)

        def predict():
            denominator = identity + sum(
                a_free[p] * powers[p + 1] for p in range(denominator_order)
            )
            numerator = sum(b[q] * powers[q] for q in range(numerator_order + 1))
            return torch.linalg.solve(denominator, numerator @ X_device)

        losses = []
        for _ in range(arma_epochs):
            optimizer.zero_grad()
            loss = torch.mean((predict() - Y_device) ** 2)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach().item())

        with torch.no_grad():
            pred_final = predict().cpu().numpy()
            Y_np = Y_device.cpu().numpy()
            rel_err_per_time = np.linalg.norm(pred_final - Y_np, axis=0) / (
                np.linalg.norm(Y_np, axis=0) + 1e-12
            )
            psnr = peak_snr(Y_np, pred_final, axis=0)
            learned_coefs = np.concatenate(
                [[1.0], a_free.detach().cpu().numpy(), b.detach().cpu().numpy()]
            )

        return learned_coefs, rel_err_per_time, losses, pred_final, psnr

    def train_polynomial_filter(self, powers_pol, X, Y, n_epochs=1000, lr=1e-2):
        """
        Train a polynomial graph filter to predict Y from X using the powers of the graph shift operator M.

        Parameters:
        - GSO_polynomial_filter: instance of PolynomialFilter with precomputed powers_of_M
        - X: torch.Tensor of shape (N, T) input signals
        - Y: torch.Tensor of shape (N, T) target signals

        Returns:
        - learned_coefs: numpy array of learned coefficients
        - rel_err_per_time: numpy array of relative errors per timepoint
        """
        import torch
        from gyraph.utils import peak_snr

        # Get powers of M from GSO_polynomial_filter
        powers = deepcopy(powers_pol)  # list/sequence of (N,N) arrays
        order = len(powers)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Stack powers into tensor (order, N, N)
        P_stack = torch.stack(
            [torch.from_numpy(np.asarray(P, dtype=np.float32)) for P in powers]
        ).to(
            device
        )  # (order,N,N)
        X_device = X.to(device)
        Y_device = Y.to(device)

        # Precompute P_i @ X for all i -> (order, N, T-1)
        PX = torch.matmul(
            P_stack, X_device.unsqueeze(0).expand(order, -1, -1)
        )  # (order, N, T-1)

        # Learnable coefficients
        coefs = torch.nn.Parameter(
            torch.zeros(order, dtype=torch.float32, device=device)
        )
        # optional: initialize with small random or with pseudoinverse solution if available

        optimizer = torch.optim.AdamW([coefs], lr=lr)

        losses = []
        for _ in range(n_epochs):
            optimizer.zero_grad()
            # predicted = sum_i coef_i * (P_i @ X)
            pred = (coefs.view(order, 1, 1) * PX).sum(dim=0)  # (N, T-1)
            loss = torch.mean(
                (pred - Y_device) ** 2
            )  # mean squared error over nodes and times
            loss.backward()
            optimizer.step()
            losses.append(loss.detach().item())

        # Results
        learned_coefs = coefs.detach().cpu().numpy()
        # Compute final per-time relative error
        with torch.no_grad():
            pred_final = (
                (coefs.view(order, 1, 1) * PX).sum(dim=0).cpu().numpy()
            )  # (N, T)
            Y_np = Y_device.cpu().numpy()
            rel_err_per_time = np.linalg.norm(pred_final - Y_np, axis=0) / (
                np.linalg.norm(Y_np, axis=0) + 1e-12
            )
            psnr = peak_snr(Y_np, pred_final, axis=0)

        return learned_coefs, rel_err_per_time, losses, pred_final, psnr

    def smooth_spatial(
        self,
        timecourse,
        positions,
        radius=0.7,
        sigma=None,
        min_neighbors=1,
        method="gaussian",
    ):
        """
        Spatially smooth node timecourses by averaging neighbors in geographic space.

        Parameters
        - timecourse: array (N_nodes, N_times)
        - positions: array (N_nodes, 2) with (lat, lon) or (y, x)
        - radius: float, search radius (same units as positions)
        - sigma: float or None, Gaussian sigma. If None set to radius/2.
        - min_neighbors: int, minimum neighbors to consider (including self). If fewer, fallback to original value.
        - method: 'gaussian' (weights = exp(-d^2/(2*sigma^2))) or 'uniform' (equal weights)

        Returns
        - smoothed: array (N_nodes, N_times)
        """
        from scipy.spatial import cKDTree

        if sigma is None:
            sigma = radius / 2.0

        # ensure shapes
        pos = np.asarray(positions)
        X = np.asarray(timecourse)
        N, T = X.shape
        assert (
            pos.shape[0] == N
        ), "positions and timecourse must have same number of nodes"

        tree = cKDTree(pos)
        smoothed = np.zeros_like(X)

        for i in range(N):
            nbrs = tree.query_ball_point(pos[i], radius)
            if len(nbrs) < min_neighbors:
                # fallback: keep original
                smoothed[i] = X[i]
                continue

            nbrs = np.array(nbrs, dtype=int)
            # distances
            dists = np.linalg.norm(pos[nbrs] - pos[i], axis=1)

            if method == "gaussian":
                w = np.exp(-0.5 * (dists / (sigma + 1e-12)) ** 2)
            elif method == "uniform":
                w = np.ones_like(dists)
            else:
                raise ValueError("Unknown method, choose 'gaussian' or 'uniform'")

            # avoid all-zero weights
            if np.all(w == 0):
                smoothed[i] = X[i]
                continue

            w = w / np.sum(w)
            # weighted average across neighbors for all timepoints
            smoothed[i] = (w[:, None] * X[nbrs]).sum(axis=0)

        return smoothed


if __name__ == "__main__":
    run()
