"""
Experiment: Various Frequency Ordering based Low-Pass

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
        experiment_name="ordering_low_pass",
        verbose=verbose,
        log_file=None
        if not save_results
        else os.path.join(RESULTS_DIR, "ordering_low_pass.log"),
        results_dir=RESULTS_DIR if save_results else None,
    )

    # Suppress noisy libraries
    if not verbose:
        set_library_log_levels("ERROR")

    logger.info("=" * 60)
    logger.info("Experiment: Various Frequency Ordering based Low-Pass")
    logger.info("=" * 60)

    # Configuration
    config = load_json(os.path.join(EXPERIMENT_DIR, "config", "config.json"))

    logger.info(f"\nConfiguration: {config}")

    experiment = Experiments(
        config=config, verbose=verbose, logger=logger, recompute=recompute
    )
    fig_collection, labels = experiment.run_experiment1()

    results = {
        "config": config,
        "timestamp": datetime.now().isoformat(),
    }

    if save_results:
        from experiments.logging_utils import save_figures

        save_figures(
            figures=fig_collection,
            filenames=[f"vortex_filtered_{label}.png" for label in labels],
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
        # Import Gyraph components
        from gyraph.graphs import Graph
        from gyraph.graphs.physical_graphs import create_torus_vortex_graph

        self.config = config
        self.verbose = verbose
        self.logger = logger
        self.recompute = recompute

        G, pos = create_torus_vortex_graph(
            length=config["length"], radius=config["radius"]
        )
        self.graph = Graph(G=G, pos=pos)
        self.graph.set_operator("advection_diffusion", normalize="left")

    def run_experiment1(self):
        # Import necessary libraries
        import matplotlib.pyplot as plt
        from tqdm import tqdm

        from gyraph.utils.metrics import directed_variation, TV, load, save

        if os.path.exists(os.path.join(DATA_DIR, "metrics.pkl")) and not self.recompute:
            dv_values, tvg_values, real_values, imag_values = load(
                os.path.join(DATA_DIR, "metrics.pkl")
            )
            if dv_values.shape[0] != self.graph.N:  # In case the graph size changed
                os.remove(os.path.join(DATA_DIR, "metrics.pkl"))
        if not os.path.exists(os.path.join(DATA_DIR, "metrics.pkl")) or self.recompute:
            os.makedirs(DATA_DIR, exist_ok=True)
            dv_values = np.array(
                [
                    directed_variation(
                        self.graph.operator.U[:, k].real, self.graph.adj_matrix
                    )
                    for k in tqdm(
                        range(self.graph.N),
                        desc="DV",
                        position=0,
                        leave=True,
                        disable=not self.verbose,
                    )
                ]
            )
            tvg_values = np.array(
                [
                    TV(self.graph.operator.U[:, k].real, self.graph.adj_matrix)
                    for k in tqdm(
                        range(self.graph.N),
                        desc="TVG",
                        position=0,
                        leave=True,
                        disable=not self.verbose,
                    )
                ]
            )
            real_values = np.array(
                [self.graph.operator.V[k].real for k in range(self.graph.N)]
            )
            imag_values = np.array(
                [np.abs(self.graph.operator.V[k].imag) for k in range(self.graph.N)]
            )
            save(
                os.path.join(DATA_DIR, "metrics.pkl"),
                (dv_values, tvg_values, real_values, imag_values),
            )

        np.random.seed(99)
        noise_image = np.random.multivariate_normal(
            np.zeros(self.graph.N), np.eye(self.graph.N)
        )

        exponent = 0.08

        gft_noise = self.graph.operator.GFT(noise_image)
        low_pass_angle = np.exp(-exponent * np.arange(self.graph.N))[
            np.argsort(self.graph.operator.angular_order)
        ]
        low_pass_amp = np.exp(-exponent * np.arange(self.graph.N))
        low_pass_real = np.exp(-exponent * np.arange(self.graph.N))[
            np.argsort(np.argsort(real_values))
        ]
        low_pass_imag = np.exp(-exponent * np.arange(self.graph.N))[
            np.argsort(np.argsort(imag_values))
        ]
        low_pass_dv = np.exp(-exponent * np.arange(self.graph.N))[
            np.argsort(np.argsort(dv_values))
        ]
        low_pass_tvg = np.exp(-exponent * np.arange(self.graph.N))[
            np.argsort(np.argsort(tvg_values))
        ]

        noise_filtered_angle = self.graph.operator.inverseGFT(
            gft_noise * low_pass_angle
        )
        noise_filtered_amp = self.graph.operator.inverseGFT(gft_noise * low_pass_amp)
        noise_filtered_real = self.graph.operator.inverseGFT(gft_noise * low_pass_real)
        noise_filtered_imag = self.graph.operator.inverseGFT(gft_noise * low_pass_imag)
        noise_filtered_dv = self.graph.operator.inverseGFT(gft_noise * low_pass_dv)
        noise_filtered_tvg = self.graph.operator.inverseGFT(gft_noise * low_pass_tvg)

        filtered = [
            noise_image,
            noise_filtered_angle,
            noise_filtered_amp,
            noise_filtered_real,
            noise_filtered_imag,
            noise_filtered_dv,
            noise_filtered_tvg,
        ]

        labels = [
            "Noise",
            "Argument",
            "Modulus",
            "Real",
            "Imaginary",
            "Directed Variation",
            "Total Variation",
        ]
        fig_collection = []
        for k in range(len(filtered)):
            fig, ax = plt.subplots(1, figsize=(4, 4))
            ax.imshow(
                filtered[k].real.reshape(
                    int(np.sqrt(self.graph.N)), int(np.sqrt(self.graph.N))
                ),
                cmap="gray",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{labels[k]}", fontsize=14)
            fig_collection.append(fig)

            if not self.verbose:
                plt.close()
            plt.show()

        return fig_collection, labels


if __name__ == "__main__":
    run()
