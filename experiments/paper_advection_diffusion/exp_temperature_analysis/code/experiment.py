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
from matplotlib.ticker import FixedLocator, FixedFormatter
import seaborn as sns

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

    results = {
        "config": config,
        "timestamp": datetime.now().isoformat(),
    }

    if save_results:
        from experiments.logging_utils import save_figures

        save_figures(
            figures=[fig1, fig2, fig3] + figs,
            filenames=[
                "temperature_prediction_summary.png",
                "temperature_prediction_performance.png",
                "temperature_prediction_performance_over_time.png",
                "temperature_prediction_error_map_gso.png",
                "temperature_prediction_error_map_gr.png",
            ],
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
            self.graph_u.set_operator("laplacian", normalize="left")
        try:
            self.graph.set_operator("advection_diffusion", normalize="left")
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

    def run_experiment1(self):
        from gyraph.utils import save
        from gyraph.filters import PolynomialFilter, DualPolynomialFilter

        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        self.logger.info(
            "Predicting future temperature values using advection-diffusion operator"
        )
        order = self.config["order"]
        if self.graph is None:
            return None

        GSO_u_polynomial_filter = PolynomialFilter(self.graph_u, order=order)
        GSO_polynomial_filter = PolynomialFilter(self.graph, order=order)
        GAGD_polynomial_filter = DualPolynomialFilter(
            self.graph, order=order, filter_type="GAGD"
        )
        GQAD_polynomial_filter = DualPolynomialFilter(
            self.graph, order=order, filter_type="GQAD"
        )
        GA_polynomial_filter = DualPolynomialFilter(
            self.graph, order=2, filter_type="GA"
        )
        GD_polynomial_filter = DualPolynomialFilter(
            self.graph, order=2, filter_type="GD"
        )

        lr = self.config["optimization_params"]["lr"]
        n_epochs = self.config["optimization_params"]["n_epochs"]

        (
            GSO_u_coefs,
            _,
            GSO_u_losses,
            _,
            GSO_u_psnr,
        ) = self.train_polynomial_filter(
            GSO_u_polynomial_filter.powers_of_M,
            self.X,
            self.Y,
            n_epochs=n_epochs,
            lr=lr,
        )
        (
            GSO_coefs,
            GSO_rel_err,
            GSO_losses,
            GSO_pred,
            GSO_psnr,
        ) = self.train_polynomial_filter(
            GSO_polynomial_filter.powers_of_M, self.X, self.Y, n_epochs=n_epochs, lr=lr
        )
        (
            GAGD_coefs,
            GAGD_rel_err,
            GAGD_losses,
            GAGD_pred,
            GAGD_psnr,
        ) = self.train_polynomial_filter(
            GAGD_polynomial_filter.powers_of_P + GAGD_polynomial_filter.powers_of_Q,
            self.X,
            self.Y,
            n_epochs=n_epochs,
            lr=lr,
        )
        (
            GQAD_coefs,
            GQAD_rel_err,
            GQAD_losses,
            GQAD_pred,
            GQAD_psnr,
        ) = self.train_polynomial_filter(
            GQAD_polynomial_filter.powers_of_R, self.X, self.Y, n_epochs=n_epochs, lr=lr
        )
        GA_coefs, _, GA_losses, _, GA_psnr = self.train_polynomial_filter(
            GA_polynomial_filter.powers_of_A, self.X, self.Y, n_epochs=n_epochs, lr=lr
        )
        GD_coefs, _, GD_losses, _, GD_psnr = self.train_polynomial_filter(
            GD_polynomial_filter.powers_of_D, self.X, self.Y, n_epochs=n_epochs, lr=lr
        )

        node_dsets = [
            GSO_u_psnr,
            GSO_psnr,
            GD_psnr,
            GA_psnr,
            GAGD_psnr,
            GQAD_psnr,
        ]
        node_lsets = [
            GSO_u_losses,
            GSO_losses,
            GD_losses,
            GA_losses,
            GAGD_losses,
            GQAD_losses,
        ]
        colors = ["gray", "red", "purple", "orange", "blue", "green"]
        markers = ["x", "o", "s", "D", "^", "v"]
        markersize = 2

        gso_labels = ["GSO (U)", "GSO", "GD", "GA", "GS", "GR"]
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

        markers = ["x", "o", "s", "s", "D", "^", "v"]
        labels = ["GSO (U)", "GSO", "GD", "GA", "GS (D)", "GS (A)", "GR"]
        colors = ["gray", "red", "purple", "orange", "blue", "blue", "green"]
        xlabels = [r"$(\ \cdot\ )^{}$".format(i) for i in range(order)]
        poly_coefs = [
            GSO_u_coefs,
            GSO_coefs,
            GD_coefs,
            GA_coefs,
            GAGD_coefs[:order],
            GAGD_coefs[order:],
            GQAD_coefs,
        ]
        for coef, label, color in zip(
            poly_coefs,
            labels,
            colors,
        ):
            ax[1, 0].plot(
                np.abs(coef),
                label=label,
                color=color,
                marker=markers[colors.index(color)],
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

        colors = ["gray", "red", "purple", "orange", "blue", "green"]
        markers = ["x", "o", "s", "D", "^", "v"]
        markers = [
            None
        ] * 6  # for cleaner look, can be set to markers as defined above if desired
        markersize = 2

        gso_labels = ["GSO (U)", "GSO", "GD", "GA", "GS", "GR"]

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

        # Second set of plots
        colors = ["gray", "red", "purple", "orange", "blue", "green"]
        # Second set of plots (use RGB tuples for colors)
        colors = [
            (0.5, 0.5, 0.5),  # gray
            (1.0, 0.0, 0.0),  # red
            (88 / 256, 178 / 256, 196 / 256),  # purple
            (233 / 256, 111 / 256, 31 / 256),  # orange
            (0.0, 0.0, 1.0),  # blue
            (0.0, 0.5, 0.0),  # green
        ]
        fig3, ax_comparison = plt.subplots(
            1, 2, gridspec_kw={"width_ratios": [3, 1]}, figsize=(6, 2.25)
        )

        # Plot mean ± std as a shaded box with mean marker
        means = np.nanmean(node_dsets, axis=1)
        stds = np.nanstd(node_dsets, axis=1)
        x_pos = np.arange(len(means))
        box_width = 0.2

        counter = 0
        # Plot a cloud of points (strip plot) for each method (mu)
        for idx, (xi, d, c, m) in enumerate(zip(x_pos, node_dsets, colors, gso_labels)):
            # Boxplot for each method
            if (
                idx == 1
            ):  # for GSO, don't plot the boxplot to better see the points, can be adjusted as desired
                continue
            counter += 1
            ax_comparison[0].boxplot(
                d - node_dsets[1],  # center on GSO for better comparison
                positions=[counter],
                widths=box_width,
                patch_artist=True,
                boxprops=dict(facecolor=c, color=c, alpha=0.3),
                whis=[10, 90],
                medianprops=dict(color="black"),
                whiskerprops=dict(color=c),
                capprops=dict(color=c),
                flierprops=dict(markerfacecolor=c, marker="o", alpha=0.2, markersize=2),
                showfliers=False,
                meanline=True,
                showmeans=True,
                meanprops=dict(color=c, linewidth=1, linestyle="-"),
                labels=[m],
            )
            # # Draw mean line manually for visibility
            mean_val = np.nanmean(d - node_dsets[1])
            # ax_comparison[0].hlines(
            #     mean_val,
            #     counter - box_width / 2,
            #     counter + box_width / 2,
            #     color="red",
            #     linewidth=2,
            #     linestyle="-",
            #     zorder=10,
            # )
            # Plot mean value as text next to each box
            ax_comparison[0].text(
                counter + 0.15,  # position to the right of the box
                mean_val,
                rf"$\mu = ${mean_val: .2f}",
                va="center",
                ha="left",
                fontsize=7,
                color=c,
                fontweight="bold",
            )

            without_outliers = d - node_dsets[1]
            without_outliers = without_outliers[
                (without_outliers > np.nanpercentile(without_outliers, 10))
                & (without_outliers < np.nanpercentile(without_outliers, 90))
            ]
            if idx == 5:
                sns.kdeplot(
                    y=without_outliers,
                    fill=True,
                    color=c,
                    label=m,
                    ax=ax_comparison[1],
                    bw_adjust=0.2,
                    alpha=0.1,
                )
            else:
                sns.kdeplot(
                    y=without_outliers,
                    fill=True,
                    color=c,
                    label=m,
                    ax=ax_comparison[1],
                    bw_adjust=1,
                    alpha=0.1,
                )
            # Plot all KDEs together in a separate figure
            mean_val = np.nanmean(d - node_dsets[1])
            ax_comparison[1].axhline(mean_val, color=c, linestyle="--", linewidth=1)
            ax_comparison[1].set_ylim(-0.3, 1.95)

        ax_comparison[0].grid(alpha=0.3)
        ax_comparison[0].set_ylabel("PSNR Gain (dB)", family="Helvetica", fontsize=8)

        # Set x-ticks at the center of each box and label them appropriately
        box_labels = [
            gso_labels[i] for i in range(len(gso_labels)) if i != 1
        ]  # skip GSO itself
        box_positions = np.arange(1, len(box_labels) + 1)
        ax_comparison[0].set_xticks(box_positions)
        ax_comparison[0].set_xticklabels(
            box_labels, rotation=0, ha="center", family="Helvetica", fontsize=8
        )
        ax_comparison[0].set_xlim(0.5, counter + 0.9)

        # Increase y-tick label size for better readability
        ax_comparison[0].tick_params(axis="y", labelsize=8)
        # Ensure ticks use Helvetica
        for lbl in (
            ax_comparison[0].get_xticklabels() + ax_comparison[0].get_yticklabels()
        ):
            lbl.set_fontfamily("Helvetica")
        # If a legend is later added, set its font to Helvetica
        leg = ax_comparison[0].get_legend()
        if leg is not None:
            for text in leg.get_texts():
                text.set_fontfamily("Helvetica")

        ax_comparison[0].legend(fontsize=7)
        ax_comparison[1].legend(fontsize=7)

        ax_comparison[1].set_xlabel("Density", family="Helvetica", fontsize=6)
        ax_comparison[1].grid(alpha=0.3)

        # Increase y-tick label size for better readability
        ax_comparison[1].tick_params(axis="both", labelsize=6)
        # Ensure ticks use Helvetica
        for lbl in (
            ax_comparison[1].get_xticklabels() + ax_comparison[1].get_yticklabels()
        ):
            lbl.set_fontfamily("Helvetica")
        # If a legend is later added, set its font to Helvetica
        leg = ax_comparison[1].get_legend()
        if leg is not None:
            for text in leg.get_texts():
                text.set_fontfamily("Helvetica")

        fig3.tight_layout()

        if not self.verbose:
            plt.close()
        plt.show()

        pos = np.asarray(self.pos_dict)
        lats = pos[:, 0]
        lons = pos[:, 1]
        # For illustration find the timepoint with maximum difference between GSO and GQ-AD
        x = np.arange(len(GSO_rel_err))
        diff_gso_gqad = np.array(GSO_rel_err) - np.array(GQAD_rel_err)
        diff_gso_gagd = np.array(GSO_rel_err) - np.array(GAGD_rel_err)
        max_diff_idx1 = np.argmax(diff_gso_gqad)
        max_diff_idx2 = np.argmax(diff_gso_gagd)

        diffs = [
            (GSO_pred[:, max_diff_idx1] - self.Y[:, max_diff_idx1].numpy())
            / np.nanmax(self.Y[:, max_diff_idx1].numpy()),
            (GSO_pred[:, max_diff_idx2] - self.Y[:, max_diff_idx2].numpy())
            / np.nanmax(self.Y[:, max_diff_idx2].numpy()),
            (GQAD_pred[:, max_diff_idx1] - self.Y[:, max_diff_idx1].numpy())
            / np.nanmax(self.Y[:, max_diff_idx1].numpy()),
            (GAGD_pred[:, max_diff_idx2] - self.Y[:, max_diff_idx2].numpy())
            / np.nanmax(self.Y[:, max_diff_idx2].numpy()),
        ]

        signals_to_plot = [
            -np.abs(diffs[3]) + np.abs(diffs[1]),  # GAGD - GSO
            -np.abs(diffs[2]) + np.abs(diffs[0]),  # GQAD - GSO
        ]

        vmax0 = (
            np.array(np.abs(signals_to_plot)).max() * 0.9
        )  # tune factor for better color contrast
        vmin0 = -vmax0

        labels = [
            "GS Performance",
            "GR Performance",
        ]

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
            (node_dsets, node_lsets, self.dates_hm[: len(x)], poly_coefs, self.windd),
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
            node_dsets, node_lsets, dates, coefs, windd = load(
                os.path.join(
                    DATA_DIR,
                    f"temperature_prediction_results_{cur_date.isoformat()}-{(cur_date + wind_window_size).isoformat()}.pkl",
                )
            )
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
            palette=["red", "blue", "green", "orange", "purple"],
            ax=ax,
            showfliers=False,
            whis=1,
            meanline=True,
            showmeans=True,
        )
        ax.set_xticklabels(["GSO", "GA-GD", "GQ-AD", "GA", "GD"])
        ax.set_title("Node-domain MSE distribution")
        ax.set_ylabel("Relative error")
        plt.tight_layout()
        if not self.verbose:
            plt.close()
        plt.show()

        fig2, ax = plt.subplots(1, figsize=(7, 3))

        markers = ["o", "s", "D", "^", "v"]
        for i, (d, m) in enumerate(
            zip(
                node_dsets,
                ["GSO", "GA-GD", "GQ-AD", "GA", "GD"],
            )
        ):
            ax.plot(
                d,
                label=m,
                color=["red", "blue", "green", "orange", "purple"][i],
                markeredgecolor="black",
                marker=markers[i],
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
