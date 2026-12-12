"""
Experiment: Advection-Diffusion on Real Geographical Temperature Data

This experiment demonstrates the use of advection-diffusion operators
for signal processing on directed graphs.
"""

import os
import json
from tqdm import tqdm
from copy import deepcopy

# Import necessary libraries
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import seaborn as sns
import cartopy.crs as ccrs
import cartopy.feature as cfeature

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
    from datetime import datetime

    # Set up logging
    logger = configure_experiment_logging(
        experiment_name="temperature_graph",
        verbose=verbose,
        log_file=None
        if not save_results
        else os.path.join(RESULTS_DIR, "temperature_graph.log"),
        results_dir=RESULTS_DIR if save_results else None,
    )

    # Suppress noisy libraries
    if not verbose:
        set_library_log_levels("ERROR")

    logger.info("=" * 60)
    logger.info("Experiment: Advection-Diffusion on Real Geographical Temperature Data")
    logger.info("=" * 60)

    # Configuration
    # Single time window configuration -> also plotting wind variability over time
    config = load_json(os.path.join(EXPERIMENT_DIR, "config", "config.json"))

    # To create multiple time windows, use the mult config -> for multi-window analysis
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
            window_config["start_date"] = cur_date.isoformat()
            window_config["end_date"] = (cur_date + wind_window_size).isoformat()

            experiment = Experiments(
                config=window_config,
                verbose=verbose,
                logger=logger,
                recompute=recompute,
            )

            fig1, angles, mean_directions, weak_wind_mask = experiment.run_experiment1()
            fig2 = experiment.run_experiment2(
                angles, mean_directions=mean_directions, weak_wind_mask=weak_wind_mask
            )

    else:
        experiment = Experiments(
            config=config, verbose=verbose, logger=logger, recompute=recompute
        )

        fig1, angles, mean_directions, weak_wind_mask = experiment.run_experiment1()
        fig2 = experiment.run_experiment2(
            angles, mean_directions=mean_directions, weak_wind_mask=weak_wind_mask
        )

    results = {
        "config": config,
        "timestamp": datetime.now().isoformat(),
    }

    if save_results:
        from experiments.logging_utils import save_figures

        save_figures(
            figures=[fig1, fig2],
            filenames=[
                "advection-field-cotedazur.png",
                "temperature-graph-modulated.png",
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
        self.path_to_resources = "./data/"
        self.logger = logger
        self.recompute = recompute

        self.temperature_data = Temperature(
            self.config,
            verbose=self.verbose,
            logger=self.logger,
            recompute=self.recompute,
        )
        start_date = self.config["start_date"]
        end_date = self.config["end_date"]
        self.logger.info("Getting data...")

        self.temperature_data.get_data(start_date, end_date)

    def run_experiment1(self):
        self.logger.info("Plotting wind and temperature distributions...")
        self.temperature_data.plot_wind_temperature_distributions()

        self.logger.info("Plotting wind map...")
        (
            fig1,
            angles,
            mean_directions,
            weak_wind_mask,
        ) = self.temperature_data.plot_wind_map()

        self.logger.info("Plotting evolution of wind...")
        self.temperature_data.plot_evolution_wind()

        return fig1, angles, mean_directions, weak_wind_mask

    def run_experiment2(self, angles, mean_directions, weak_wind_mask):
        # Create temperature graph based on wind directions
        self.logger.info("Creating temperature graph based on wind directions...")
        # fig3 = self.temperature_data.create_temperature_graph(angles)
        G, pos, fig2 = self.temperature_data.create_temperature_graph_modulated(
            angles, mean_directions, weak_wind_mask, lbd=self.config["lbd"]
        )

        self.temperature_data.check_graph_spectra(G=G, pos=pos)

        return fig2

    def run_experiment3(self):
        from datetime import datetime

        temperature_data = Temperature(
            self.config, verbose=False, logger=self.logger, recompute=self.recompute
        )

        start_date = datetime.fromisoformat(self.config["start_date"])
        end_date = datetime.fromisoformat(self.config["end_date"])
        cur_date = deepcopy(start_date)

        wind_window_size = datetime.fromisoformat(
            self.config["parameters_wind_choice"]["wind_window_size"]
        ) - datetime.fromisoformat("2000-01-01T00:00:00")

        wind_directions_variability = []
        self.logger.info("Computing wind direction variability over time windows...")

        n_windows = (end_date - start_date) // wind_window_size
        for i in tqdm(range(int(n_windows)), desc="Parsing time windows"):
            cur_date = start_date + i * wind_window_size
            temperature_data.get_data(cur_date, cur_date + wind_window_size)
            wind_directions_variability.append(
                temperature_data.plot_wind_temperature_distributions()
            )

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.boxplot(wind_directions_variability)

        # plot per-box mean line
        means = [np.mean(np.asarray(v)) for v in wind_directions_variability]
        x = np.arange(1, len(means) + 1)
        xticks = np.arange(1, len(means) + 1, len(means) / 20)

        tick_dates = [start_date + i * wind_window_size for i in xticks]
        tick_labels = [dt.strftime("%Y-%m-%d") for dt in tick_dates]
        ax.set_xticks(xticks)
        ax.set_xticklabels(tick_labels, rotation=45, ha="right")
        ax.set_xlabel("Window start time")

        ax.plot(
            x,
            means,
            color="red",
            marker="o",
            linestyle="-",
            markersize=2,
            label=f"Mean = {np.mean(means): .2f}",
        )
        ax.legend()

        ax.set_title("Wind Direction Variability")
        ax.set_ylabel("Standard Deviation")

        if not self.verbose:
            plt.close()
        plt.show()

        return fig


class Temperature:
    def __init__(
        self, config: dict, verbose: bool = True, logger=None, recompute: bool = False
    ):
        self.config = config
        self.verbose = verbose
        self.path_to_resources = "./data/"
        self.logger = logger
        self.start_date = None
        self.end_date = None
        self.recompute = recompute

        from gyraph.utils import save, load

        # coordinates of boundaries of study zones
        def create_dic_borne(N, S, W, E):
            dic = {"uly": N, "lry": S, "ulx": W, "lrx": E}
            return dic

        self.domains = {
            "NW": create_dic_borne(51.896, 46.25, -5.842, 2),
            "SE": create_dic_borne(46.25, 41.1, 2, 9.842),
        }

        zone, day, _ = self.config["zone"], self.config["day"], self.config["param"]
        fname = os.path.join(
            self.path_to_resources,
            "temperature_cotedazure_graph_data",
            zone + day + ".csv",
        )
        if (
            os.path.exists(os.path.join(DATA_DIR, f"dataframe_{zone}_{day}.pkl"))
            and not self.recompute
        ):
            self.df = load(os.path.join(DATA_DIR, f"dataframe_{zone}_{day}.pkl"))
        else:
            # NOTE: Make sure to avoid recomputing this step unnecessarily
            self.df = pd.read_csv(fname, parse_dates=[4])
            # collapse potential duplicates by station and timestamp using NaN-aware mean
            agg_cols = [c for c in self.df.columns if c not in ["number_sta", "date"]]
            self.df = self.df.groupby(["number_sta", "date"], as_index=False)[
                agg_cols
            ].agg(lambda x: np.nanmean(x.values))
            self.df = self.clean_data()

            save(os.path.join(DATA_DIR, f"dataframe_{zone}_{day}.pkl"), self.df)

        # Coordinates of studied area boundaries
        lllat = self.domains[zone]["lry"]  # lower left latitude
        urlat = self.domains[zone]["uly"]  # upper right latitude
        lllon = self.domains[zone]["ulx"]  # lower left longitude
        urlon = self.domains[zone]["lrx"]  # upper right longitude
        self.extent = [lllon, urlon - 2, lllat + 1, urlat]

    def clean_data(self):
        # Get the station with all the dates
        stations_id = self.df[["number_sta"]].drop_duplicates().to_numpy()
        stations_id = np.array([station_id[0] for station_id in stations_id])
        station_ref_date = np.argmax(
            [
                len(
                    self.df[self.df["number_sta"] == station_id][
                        "date"
                    ].drop_duplicates()
                )
                for station_id in stations_id
            ]
        )
        ref_station_id = stations_id[station_ref_date]
        all_dates = (
            self.df[self.df["number_sta"] == ref_station_id]["date"]
            .drop_duplicates()
            .to_numpy()
        )

        if self.verbose:
            self.logger.info("Filling missing station/date rows...")
        feature_cols = [c for c in self.df.columns if c not in ["number_sta", "date"]]
        all_dates = pd.to_datetime(all_dates)
        rows_to_add = []
        for station_id in tqdm(stations_id):
            station_df = self.df[self.df["number_sta"] == station_id]
            existing_dates = pd.to_datetime(station_df["date"].drop_duplicates())
            missing_dates = np.setdiff1d(all_dates, existing_dates)
            template = station_df.iloc[0]
            for d in missing_dates:
                row = {"number_sta": station_id, "date": d}
                for col in feature_cols:
                    if col in ["lat", "lon", "height_sta"] and col in template:
                        row[col] = template[col]
                    else:
                        row[col] = np.nan
                rows_to_add.append(row)
        if len(rows_to_add) > 0:
            self.df = pd.concat([self.df, pd.DataFrame(rows_to_add)], ignore_index=True)
            self.df.sort_values(["number_sta", "date"], inplace=True)
            self.df.reset_index(drop=True, inplace=True)

        # Now we keep only dates that were originally owned by the ref station
        self.df = self.df[self.df["date"].isin(all_dates)]
        assert np.all(
            np.array(
                [
                    len(
                        self.df[self.df["number_sta"] == station_id][
                            "date"
                        ].drop_duplicates()
                    )
                    for station_id in stations_id.ravel()
                ]
            )
            == len(all_dates)
        )

        return self.df

    def get_data(self, start_date, end_date):
        from collections import Counter

        stations_id = self.df[["number_sta"]].drop_duplicates().to_numpy()
        stations_id = np.array([station_id[0] for station_id in stations_id])

        bad_nodes = np.array(
            [
                np.isnan(self.df[self.df["number_sta"] == station_id]["t"]).sum()
                for station_id in stations_id
            ]
        )
        stations_id = stations_id[bad_nodes < np.quantile(bad_nodes, 0.5)]
        self.df = self.df[self.df["number_sta"].isin(stations_id)]
        self.logger.info(
            f"Keeping {len(stations_id)} stations out of {len(bad_nodes)} after removing high-NaN stations"
        )

        # keep only dates where all remaining stations have non‑NaN temperature
        date_counts_t = self.df.groupby("date")["t"].apply(lambda s: s.notna().sum())
        common_dates_t = date_counts_t[
            date_counts_t == len(stations_id)
        ].index.sort_values()

        # Store positions
        unique_positions = np.array(
            [
                list(
                    self.df[self.df["number_sta"] == station_id].iloc[0][["lat", "lon"]]
                )
                for station_id in stations_id
            ]
        )
        self.positions = unique_positions

        # Store dates (not from config to allow multiple calls)
        self.start_date = start_date
        self.end_date = end_date

        # Actual data extraction
        d_sub = self.df[self.df["date"].isin(common_dates_t)].copy()
        d_sub.sort_values(["date", "number_sta"], inplace=True)
        d_sub = d_sub[(start_date < d_sub["date"]) & (d_sub["date"] < end_date)]

        # Just take the first occurrence of each station
        unique_positions = np.array(
            [
                list(d_sub[d_sub["number_sta"] == station_id].iloc[0][["lat", "lon"]])
                for station_id in stations_id
            ]
        )

        raw_t = []
        raw_windd = []
        raw_winfd = []
        raw_date = []
        raw_height = []

        valid_df = []
        valid_lengths = []

        for k in range(len(stations_id)):
            row = d_sub[d_sub["number_sta"] == stations_id[k]]
            valid_df.append(row)
            valid_lengths.append(len(row))
            raw_t.append(list(row["t"]))
            raw_windd.append(list(row["dd"]))
            raw_winfd.append(list(row["ff"]))
            raw_date.append(list(row["date"]))
            raw_height.append(list(row["height_sta"]))

        lengths_data = [len(raw_t[node_idx]) for node_idx in range(len(raw_t))]
        count_data = np.array(list(Counter(lengths_data).items()))
        count_data = np.sort(count_data, axis=0)
        standard_lengths = count_data[np.array(count_data)[:, 1].argmax()][0]

        t = []
        windd = []
        winfd = []
        positions = []
        heights = []
        dates = []

        def _interp(series_vals):
            # force non-numeric entries to NaN so interpolation can act on them
            s = pd.Series(pd.to_numeric(series_vals, errors="coerce"), dtype=float)
            if s.isna().all():
                return s.fillna(0).to_numpy()
            s = s.interpolate(limit_direction="both")
            s = s.ffill().bfill()
            return s.to_numpy()

        # Remove all the bad nodes
        for k in range(len(raw_t)):
            condition1 = len(raw_t[k]) == standard_lengths
            condition2 = np.isnan(np.array(raw_t[k])).sum() == 0
            # condition3 = np.isnan(np.array(raw_windd[k])).sum() == 0
            # condition4 = np.isnan(np.array(raw_winfd[k])).sum() == 0
            if condition1 and condition2:
                # Interpolation especially works on wind data
                node_t = _interp(raw_t[k])
                node_windd = _interp(raw_windd[k])
                node_winfd = _interp(raw_winfd[k])

                # drop only if interpolation still left NaNs (e.g., empty series)
                if (
                    np.isnan(node_t).sum() == 0
                    and np.isnan(node_windd).sum() == 0
                    and np.isnan(node_winfd).sum() == 0
                ):
                    t.append(node_t)
                    windd.append(node_windd)
                    winfd.append(node_winfd)
                    positions.append(self.positions[k])
                    heights.append(raw_height[k])
                    dates.append(raw_date[k])

        # Simple geographical filtering (lat < 8.6) to remove island stations
        positions = np.array(positions)
        mask = positions[:, 1] < 8.6
        self.positions = positions[mask]
        dates = np.array(dates[0])
        self.dates = np.array([(date - dates[0]).total_seconds() for date in dates])
        heights = np.array(heights)[:, 0]
        self.windd = np.array(windd)[mask]
        self.winfd = np.array(winfd)[mask]
        self.t = np.array(t)[mask]

        self.logger.info("Number of nodes: %d", len(self.positions))

    def plot_wind_temperature_distributions(self):
        from gyraph.utils import circular_stats

        # Wind directions
        _, ax = plt.subplots(1, 4, figsize=(10, 1))
        # Plot 1
        ax[0].plot(self.dates, self.winfd.mean(axis=0), label="mean")
        ax[0].fill_between(
            self.dates,
            self.winfd.mean(axis=0) - self.winfd.std(axis=0),
            self.winfd.mean(axis=0) + self.winfd.std(axis=0),
            color="gray",
            alpha=0.5,
            label="Std Dev",
        )
        ax[0].set_xlabel("Time Index")
        ax[0].set_ylabel("Wind Speeds (m/s)")
        ax[0].set_title("Wind Speeds")
        ax[0].legend()

        # Plot 2
        ax[1].hist(
            self.winfd.mean(axis=1),
            density=False,
            bins=10,
            alpha=0.8,
            label="Avg (over time) \nWind Speed (m/s)",
        )

        ax[1].set_title("Avg Wind Speed")
        ax[1].legend()

        # Plot 3
        main_directions_per_node = np.array(
            [
                circular_stats(self.windd[k], self.winfd[k])[0]
                if self.winfd[k].sum() > 0
                else circular_stats(self.windd[k])[0]
                for k in range(self.windd.shape[0])
            ]
        )
        ax[2].hist(
            main_directions_per_node,
            density=False,
            bins=10,
            alpha=0.8,
            label="Main Wind Directions (degrees)",
        )

        ax[2].set_title("Main Wind directions")

        cmap = cm.get_cmap("viridis", len(self.windd))

        for k in range(len(self.t)):
            sns.kdeplot(
                self.t[k],
                color=cmap(k / len(self.t)),
                alpha=0.5,
                ax=ax[3],
                warn_singular=False,
            )
        ax[3].set_title("Temperature per stations")

        if not self.verbose:
            plt.close()
        plt.show()

    def plot_wind_map(self):
        from scipy.spatial import cKDTree
        from gyraph.utils import circular_stats

        # circular mean of angles in degrees
        mean_directions = np.array(
            [
                circular_stats(self.windd[k], self.winfd[k])[0]
                if self.winfd[k].sum() > 0
                else circular_stats(self.windd[k])[0]
                for k in range(self.windd.shape[0])
            ]
        )

        # rotate and flip from meteorological convention to mathematical convention
        # e.g meteorological: north = 0 deg, east = 90 deg
        angles = ((-mean_directions + 90) % 360) / 180 * np.pi
        # 1 is an arbitrary threshold for weak wind i.e close to 0 wind
        weak_wind_mask = self.winfd.mean(axis=1) < 1

        # Extract positions and angles for the flow field
        x = self.positions[:, 1]  # Longitude
        y = self.positions[:, 0]  # Latitude
        u = np.cos(angles) * 0.05  # X-component of the direction
        v = np.sin(angles) * 0.05  # Y-component of the direction
        # Smooth the flow field components
        # Create a KDTree for efficient neighbor search
        tree = cKDTree(np.c_[x, y])

        # Define smoothing parameters
        smoothing_radius = 0.5  # Radius to consider neighbors

        # Initialize smoothed components
        u_smooth = np.zeros_like(u)
        v_smooth = np.zeros_like(v)

        # Smooth the flow field components
        for i, (xi, yi) in enumerate(zip(x, y)):
            # Find neighbors within the smoothing radius
            indices = tree.query_ball_point([xi, yi], smoothing_radius)
            # Compute the mean of the neighbors
            u_smooth[i] = np.mean(u[indices])
            v_smooth[i] = np.mean(v[indices])

        # Replace original components with smoothed ones
        u, v = u_smooth, v_smooth
        # Plot the flow field
        fig = plt.figure(figsize=(6, 3))
        # Select projection
        ax = plt.axes(projection=ccrs.PlateCarree())

        # Add coastlines and borders
        ax.coastlines(resolution="10m", linewidth=1)
        ax.add_feature(cfeature.BORDERS.with_scale("10m"))

        # Show only the area we defined
        ax.set_extent(self.extent)
        ax.quiver(
            x,
            y,
            u,
            v,
            angles="xy",
            scale_units="xy",
            scale=0.1,
            color="red",
            alpha=0.8,
            edgecolors="k",
            linewidth=0.3,
        )

        # Add graph nodes for reference
        ax.scatter(
            x, y, color="white", s=10, label="Stations", edgecolors="k", linewidth=0.5
        )

        # Add labels and title
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        # ax.set_title("Flow Field of Directed Graph")
        ax.legend(loc="lower right", fontsize=12)

        if not self.verbose:
            plt.close()
        plt.show()

        return fig, angles, mean_directions, weak_wind_mask

    def plot_evolution_wind(self):
        from datetime import timedelta
        from scipy.spatial import cKDTree
        from matplotlib.widgets import Slider

        # prepare time dimension
        self.nbtime = self.windd.shape[1]

        # positions
        x = self.positions[:, 1]  # Longitude
        y = self.positions[:, 0]  # Latitude

        # KDTree and neighbor indices for smoothing (depends only on positions)
        tree = cKDTree(np.c_[x, y])
        smoothing_radius = 0.5
        neighbor_indices = [
            tree.query_ball_point([xi, yi], smoothing_radius) for xi, yi in zip(x, y)
        ]

        def angles_to_uv(angle_rad):
            u_raw = np.cos(angle_rad) * 0.05
            v_raw = np.sin(angle_rad) * 0.05
            u_smooth = np.zeros_like(u_raw)
            v_smooth = np.zeros_like(v_raw)
            for i, inds in enumerate(neighbor_indices):
                # inds always contains at least i (self)
                u_smooth[i] = np.mean(u_raw[inds])
                v_smooth[i] = np.mean(v_raw[inds])
            return u_smooth, v_smooth

        # initial index and components
        initial_idx = 0
        init_angles = ((-self.windd[:, initial_idx] + 90) % 360) / 180 * np.pi
        u_init, v_init = angles_to_uv(init_angles)

        # Plot the flow field with slider
        fig = plt.figure(figsize=(4, 3))
        ax = plt.axes(projection=ccrs.PlateCarree())

        ax.coastlines(resolution="10m", linewidth=1)
        ax.add_feature(cfeature.BORDERS.with_scale("10m"))
        ax.set_extent(self.extent)

        # quiver and scatter (keep references for updating)
        quiv = ax.quiver(
            x,
            y,
            u_init,
            v_init,
            angles="xy",
            scale_units="xy",
            scale=0.08,
            color="red",
            alpha=0.8,
            edgecolors="k",
            linewidth=0.3,
        )

        _ = ax.scatter(
            x, y, color="white", s=10, label="Stations", edgecolors="k", linewidth=0.5
        )

        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        timestamp = timedelta(seconds=self.dates[initial_idx])
        title = ax.set_title(f"Flow Field of Directed Graph at time: {timestamp}")

        # Slider axis: place it under the map
        slider_ax = fig.add_axes([0.18, 0.03, 0.64, 0.03])
        slider = Slider(
            slider_ax,
            "time",
            valmin=0,
            valmax=max(0, self.nbtime - 1),
            valinit=initial_idx,
            valstep=1,
        )

        # update function for slider
        def update(val):
            idx = int(slider.val)
            # compute angles at this time index per station
            angles = ((-self.windd[:, idx] + 90) % 360) / 180 * np.pi
            u, v = angles_to_uv(angles)
            quiv.set_UVC(u, v)
            timestamp = timedelta(seconds=self.dates[idx])

            title.set_text(f"Flow Field of Directed Graph at time: {timestamp}")
            fig.canvas.draw_idle()

        slider.on_changed(update)

        if not self.verbose:
            plt.close()
        plt.show()

    def check_graph_spectra(self, G, pos):
        from matplotlib.widgets import Slider
        from gyraph.graphs import Graph

        graph = Graph(G=G, pos=pos)
        graph.set_operator(name="advection_diffusion", normalize="left")

        # interactive plot of eigenvectors U columns with a slider
        import matplotlib.pyplot as plt

        # retrieve eigenvectors matrix from operator
        U = getattr(graph.operator, "U", None)
        if U is None:
            self.logger.info("Graph operator has no eigenvectors U to plot.")
            return

        # ensure 2D array: shape (n_nodes, n_eigs)
        U = np.atleast_2d(U)
        if U.shape[0] < U.shape[1]:
            U = U.T

        # if complex, plot real part (change to np.abs if magnitude preferred)
        if np.iscomplexobj(U):
            U_plot = np.real(U)
        else:
            U_plot = U.copy()

        # node ordering consistent with pos keys
        nodelist = list(G.nodes())
        coords = np.array([pos[n] for n in nodelist])  # pos expected as (lon, lat)
        xs = coords[:, 0]
        ys = coords[:, 1]

        n_eigs = U_plot.shape[1]

        # initial plot
        fig = plt.figure(figsize=(4, 3))
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.coastlines(resolution="10m", linewidth=1)
        ax.add_feature(cfeature.BORDERS.with_scale("10m"))
        ax.set_extent(self.extent)

        sc = ax.scatter(xs, ys, c=U_plot[:, 0], cmap="coolwarm", s=30, edgecolors="k")
        title = ax.set_title("Eigenvector column 0 / component 0")

        # colorbar in a separate axes
        cax = fig.add_axes([0.92, 0.25, 0.02, 0.5])
        cb = plt.colorbar(sc, cax=cax)
        cb.set_label("Component value")

        # slider axis below map
        slider_ax = fig.add_axes([0.18, 0.05, 0.64, 0.03])
        slider = Slider(
            slider_ax, "eig idx", 0, max(0, n_eigs - 1), valinit=0, valstep=1
        )

        def update(val):
            idx = int(slider.val)
            arr = U_plot[:, graph.operator.angular_order[idx]].real
            # center colormap around zero using max absolute value (good for eigenvectors)
            m = np.max(np.abs(arr))
            if m == 0 or np.isnan(m):
                m = 1e-6
            vmin, vmax = -0.6 * m, 0.6 * m

            # update scatter and colorbar limits
            sc.set_array(arr)
            sc.set_clim(vmin, vmax)
            try:
                cb.mappable.set_clim(vmin, vmax)
                cb.update_normal(sc)
            except Exception:
                # fallback if colorbar methods differ by matplotlib version
                pass
            title.set_text(f"Eigenvector column {idx}")
            # update colorbar scale if desired (kept constant here)
            fig.canvas.draw_idle()

        slider.on_changed(update)

        if not self.verbose:
            plt.close()
        plt.show()

    def create_temperature_graph_modulated(
        self, angles, mean_directions, weak_wind_mask, lbd
    ):
        from gyraph.operators.jordan_destroy import (
            destroy_jordan_blocks,
            destroy_zero_eigenvals,
        )
        from gyraph.utils import save

        self.logger.info("Create a graph based on temperature data")

        G_support = self.create_support_graph()
        G_wind = self.create_direction_graph(G_support, angles, weak_wind_mask)

        # Build adjacency matrices with a consistent node ordering
        n = len(self.positions)
        nodelist = list(range(n))
        A_support = nx.to_numpy_array(G_support, nodelist=nodelist, dtype=float)
        A_wind = nx.to_numpy_array(G_wind, nodelist=nodelist, dtype=float)

        # Convex combination (preserves node matching because nodelist is identical)
        A_mod = lbd * A_wind + (1.0 - lbd) * A_support

        pre_diag = deepcopy(A_mod)
        A_mod = destroy_jordan_blocks(A_mod, max_iter=10000)
        A_mod = destroy_zero_eigenvals(A_mod, eps=5e-2, max_iter=10000)

        added_edges = A_mod - pre_diag

        self.logger.info(f"Number of added edges {np.abs(added_edges).sum()}")
        added_edges = np.array(np.where(added_edges)).T

        # Build a weighted directed graph from the combined adjacency
        G_mod = nx.from_numpy_array(A_mod, create_using=nx.DiGraph)

        # keep position attributes consistent
        for i, pos in enumerate(self.positions):
            G_mod.nodes[i]["pos"] = pos

        # Plot the modulated graph (edge transparency/width reflects weight)
        fig = plt.figure(figsize=(6, 3))
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.coastlines(resolution="10m", linewidth=1)
        ax.add_feature(cfeature.BORDERS.with_scale("10m"))
        ax.set_extent(self.extent)
        # ax.set_title("Modulated Graph (convex combination)")

        pos_dict = {i: (pos[1], pos[0]) for i, pos in enumerate(self.positions)}
        max_w = A_mod.max() if A_mod.size > 0 else 1.0
        edge_threshold = max_w * 1e-3  # filter negligible edges for plotting

        for u, v, d in G_mod.edges(data=True):
            w = float(d.get("weight", 1.0))
            if w <= edge_threshold:
                continue

            if G_wind.has_edge(u, v):
                # bidirectional edge -> plot as a double arrow
                start_pos = pos_dict[u]
                end_pos = pos_dict[v]
                # compute edge vector angle (radians 0..2pi) and map to a circular colormap
                dx = end_pos[0] - start_pos[0]
                dy = end_pos[1] - start_pos[1]
                edge_angle = (np.arctan2(dy, dx) + 2 * np.pi) % (2 * np.pi)
                # use the station wind angles (circular mean of source and target) instead of geometric edge angle
                src_ang = angles[int(u)]
                # circular mean via complex representation, normalized to [0, 2*pi)
                edge_angle = src_ang % (2 * np.pi)

                cmap = cm.get_cmap("hsv")  # circular colormap
                color = cmap(edge_angle / (2 * np.pi))
                curve = 0
                if not self.config["plot_colored"]:
                    color = "red"
                    curve = 0.2
                # draw arrow colored by angle, keep alpha proportional to weight
                ax.annotate(
                    "",
                    xy=(end_pos[0], end_pos[1]),
                    xycoords="data",
                    xytext=(start_pos[0], start_pos[1]),
                    textcoords="data",
                    arrowprops=dict(
                        arrowstyle="->",
                        color=color,
                        lw=1,
                        alpha=0.9,
                        shrinkA=2.5,
                        shrinkB=2.5,
                        connectionstyle=f"arc3, rad={curve}",
                        linewidth=0.4,
                        mutation_scale=3,
                    ),
                )
            else:
                if not G_support.has_edge(u, v):
                    # edge from support only -> plot as a simple line
                    continue
                start_pos = pos_dict[u]
                end_pos = pos_dict[v]
                ax.annotate(
                    "",
                    xy=(end_pos[0], end_pos[1]),
                    xycoords="data",
                    xytext=(start_pos[0], start_pos[1]),
                    textcoords="data",
                    arrowprops=dict(
                        arrowstyle="-",
                        color="black",
                        lw=1,
                        alpha=0.5,
                        shrinkA=2.5,
                        shrinkB=2.5,
                    ),
                )
        # draw a small circular legend (color wheel) once on the figure
        if not hasattr(ax, "_angle_legend_drawn"):
            ax._angle_legend_drawn = True
            inset_ax = fig.add_axes([0.68, 0.16, 0.09, 0.09], projection="polar")

            theta = np.linspace(0, 2 * np.pi, 360)
            r = np.ones_like(theta)
            inset_ax.scatter(theta, r, c=theta / (2 * np.pi), cmap="hsv", s=8, lw=0)
            inset_ax.tick_params(axis="both", which="major", pad=-3)
            inset_ax.set_yticklabels([])
            inset_ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2])
            inset_ax.set_xticklabels(
                [r"$0$", r"$\frac{\pi}{2}$", r"$\pi$", r"$\frac{3\pi}{2}$"], fontsize=5
            )
            # inset_ax.set_title("Angle (deg)", fontsize=8, pad=6)
            inset_ax.grid(False)
            # hide the polar frame for a cleaner wheel
            try:
                inset_ax.spines["polar"].set_visible(False)
            except Exception:
                pass

        nx.draw_networkx_nodes(
            G_mod,
            pos=pos_dict,
            node_size=20,
            node_color="white",
            edgecolors="black",
            linewidths=0.5,
            ax=ax,
        )

        if not self.verbose:
            plt.close()
        plt.show()

        # Save graph info (adjacency, graph, and relevant data)
        infos = {
            "adj": A_mod,
            "adj_u": A_support,
            "graph": G_mod,
            "temperature": self.t,
            "position": self.positions,
            "dates": self.dates,
            "windd": self.windd,
            "winfd": self.winfd,
            "lambda": lbd,
            "mean_directions": mean_directions,
        }

        out_dir = os.path.join(
            self.path_to_resources,
            "temperature_cotedazure_graph_data/",
            self.config["zone"] + self.config["day"] + "_windows",
        )
        os.makedirs(out_dir, exist_ok=True)
        out_file = os.path.join(
            out_dir,
            self.config["zone"]
            + self.config["day"]
            + f"_graphinfos_{self.start_date}-{self.end_date}.pkl",
        )
        save(out_file, infos)

        return G_mod, pos_dict, fig

    def create_direction_graph(self, G_support, angles, weak_wind_mask):
        G_wind = deepcopy(G_support)
        max_angles = np.pi / 3
        for i, angle in enumerate(angles):
            if weak_wind_mask[i]:
                continue  # skip weak wind nodes
            neighbors = list(G_wind.neighbors(i))
            for neighbor in neighbors:
                angle_to_neighbor = np.arctan2(
                    self.positions[neighbor, 0] - self.positions[i, 0],
                    self.positions[neighbor, 1] - self.positions[i, 1],
                )
                angle_diff = np.abs((angle_to_neighbor - angle) % (2 * np.pi))
                angle_diff = min(angle_diff, 2 * np.pi - angle_diff)
                if angle_diff > max_angles:
                    if G_wind.has_edge(i, neighbor):
                        G_wind.remove_edge(i, neighbor)

        _ = plt.figure(figsize=(4, 3))
        ax = plt.axes(projection=ccrs.PlateCarree())
        # Add coastlines and borders
        ax.coastlines(resolution="10m", linewidth=1)
        ax.add_feature(cfeature.BORDERS.with_scale("10m"))

        # Show only the area we defined
        ax.set_extent(self.extent)
        ax.set_title("Modulated support based on wind direction")
        # Plot directed and undirected edges
        pos_dict = {
            i: (pos[1], pos[0]) for i, pos in enumerate(self.positions)
        }  # Convert to (lon, lat)
        for edge in G_wind.edges():
            start_pos = pos_dict[edge[0]]
            end_pos = pos_dict[edge[1]]
            start_x, start_y = start_pos[0], start_pos[1]
            end_x, end_y = end_pos[0], end_pos[1]
            ax.annotate(
                "",
                xy=(end_x, end_y),
                xycoords="data",
                xytext=(start_x, start_y),
                textcoords="data",
                arrowprops=dict(
                    arrowstyle="->",
                    color="black",
                    lw=1.0,
                    shrinkA=2.5,
                    shrinkB=2.5,
                    zorder=-5,
                    alpha=0.8,
                    connectionstyle="arc3,rad=0.1",
                ),
            )

        # Plot nodes
        nx.draw_networkx_nodes(
            G_wind,
            pos=pos_dict,
            node_size=20,
            node_color="white",
            alpha=1,
            edgecolors="black",
            linewidths=0.5,
            ax=ax,
        )
        if not self.verbose:
            plt.close()
        plt.show()

        return G_wind

    def create_support_graph(self):
        from scipy.spatial import Delaunay
        from scipy.spatial import cKDTree

        self.logger.info("Create a support graph based on proximity")

        # SUPPORT BASED ON PROXIMITY
        proximity_threshold = 1  # Define the maximum distance for proximity
        max_neighbours = 6  # Define the maximum number of neighbours

        undirected_edges = []
        G = nx.DiGraph()
        for i, pos in enumerate(self.positions):
            G.add_node(i, pos=pos)

        # Build planar points for triangulation (use lon, lat)
        pts = np.c_[self.positions[:, 1], self.positions[:, 0]]

        try:
            tri = Delaunay(pts)
            edges_set = set()
            # For each triangle, add the three edges (undirected) and add both directions to DiGraph
            for simplex in tri.simplices:
                a, b, c = simplex
                for u, v in ((a, b), (b, c), (c, a)):
                    if u == v:
                        continue
                    G.add_edge(u, v)
                    G.add_edge(v, u)
                    edges_set.add((min(u, v), max(u, v)))
            undirected_edges.extend(list(edges_set))
        except Exception as exc:
            # Fallback: if triangulation fails (degenerate config), build a small k-NN graph
            self.logger.info(
                f"Delaunay triangulation failed: {exc}. Falling back to k-NN."
            )

            pts_tree = cKDTree(pts)
            k = min(6, len(pts) - 1)
            edges_set = set()
            for i in range(len(pts)):
                dists, idxs = pts_tree.query(pts[i], k=k + 1)
                for j in idxs[1:]:
                    if i == j:
                        continue
                    G.add_edge(i, j)
                    G.add_edge(j, i)
                    edges_set.add((min(i, j), max(i, j)))
            undirected_edges.extend(list(edges_set))

        # Remove edges that connect points that are too far and enforce a per-node neighbour cap
        # Compute distances for each undirected edge (undirected_edges contains (min, max) pairs)
        edge_dist_list = []
        for a, b in undirected_edges:
            d = np.linalg.norm(self.positions[a] - self.positions[b])
            edge_dist_list.append(((a, b), d))

        # Keep only edges below the proximity threshold
        close_edges = [edge for edge, d in edge_dist_list if d <= proximity_threshold]

        # Enforce max_neighbours per node by keeping the closest edges for each node
        adj_candidates = {i: [] for i in range(len(self.positions))}
        for (a, b), d in edge_dist_list:
            if (a, b) in close_edges:
                adj_candidates[a].append((b, d))
                adj_candidates[b].append((a, d))

        kept_undirected = set()
        for node, nbrs in adj_candidates.items():
            if not nbrs:
                continue
            nbrs_sorted = sorted(nbrs, key=lambda x: x[1])
            for nb, dist in nbrs_sorted[:max_neighbours]:
                kept_undirected.add((min(node, nb), max(node, nb)))

        # Update undirected_edges list
        undirected_edges = list(kept_undirected)

        # Remove any directed edges in G that correspond to removed undirected pairs
        removed_count = 0
        for u, v in list(G.edges()):
            if u == v:
                continue
            pair = (min(u, v), max(u, v))
            if pair not in kept_undirected:
                # remove both directions if present
                if G.has_edge(u, v):
                    G.remove_edge(u, v)
                    removed_count += 1
                if G.has_edge(v, u):
                    G.remove_edge(v, u)
                    removed_count += 1

        self.logger.info(
            f"Filtered edges: kept {len(kept_undirected)} undirected pairs, removed ~{removed_count} directed edges"
        )

        _ = plt.figure(figsize=(4, 3))
        ax = plt.axes(projection=ccrs.PlateCarree())
        # Add coastlines and borders
        ax.coastlines(resolution="10m", linewidth=1)
        ax.add_feature(cfeature.BORDERS.with_scale("10m"))

        # Show only the area we defined
        ax.set_extent(self.extent)
        ax.set_title("Support based on proximity")
        # Plot directed and undirected edges
        pos_dict = {
            i: (pos[1], pos[0]) for i, pos in enumerate(self.positions)
        }  # Convert to (lon, lat)
        for edge in undirected_edges:
            start_pos = pos_dict[edge[0]]
            end_pos = pos_dict[edge[1]]
            start_x, start_y = start_pos[0], start_pos[1]
            end_x, end_y = end_pos[0], end_pos[1]
            ax.annotate(
                "",
                xy=(end_x, end_y),
                xycoords="data",
                xytext=(start_x, start_y),
                textcoords="data",
                arrowprops=dict(
                    arrowstyle="-",
                    color="black",
                    lw=1.0,
                    shrinkA=2.5,
                    shrinkB=2.5,
                    zorder=-5,
                    alpha=0.8,
                ),
            )

        # Plot nodes
        nx.draw_networkx_nodes(
            G,
            pos=pos_dict,
            node_size=20,
            node_color="white",
            alpha=1,
            edgecolors="black",
            linewidths=0.5,
            ax=ax,
        )
        if not self.verbose:
            plt.close()
        plt.show()

        return G


if __name__ == "__main__":
    run()
