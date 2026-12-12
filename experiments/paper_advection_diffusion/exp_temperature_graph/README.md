# Experiment: Advection-Diffusion on Real Geographical Temperature Data

Produces **Fig. 4a**, the advection field over the Côte d'Azur stations
(`advection-field-cotedazur.png`), and **Fig. 4b**, the wind-modulated
temperature graph (`temperature-graph-modulated.png`).

The graph is also saved as data, and is what `exp_graph_filter` and
`exp_temperature_analysis` read. Run this experiment before either of them.

## Sub-experiments

| Sub-experiment | Description |
|----------------|-------------|
| `run_experiment1` | Plots wind-temperature distributions, wind direction maps, and wind evolution from meteorological data |
| `run_experiment2` | Creates a wind-modulated directed temperature graph based on computed wind directions and checks its spectral properties |
| `run_experiment3` | Computes wind direction variability over time windows and plots the temporal variation |
