## Graph Diffusion-Advection Operator

This is the repository gathering the experiments for the paper *"Graph
Diffusion-Advection Operator for Directed Graph Signal Processing"*. Every
figure in the paper and in the supplementary material can be regenerated from
here, and nothing in this repository is needed for anything else.

### Installation

GyRAPH, the library these experiments call, is installed **from its repository,
not from PyPI**. The releases on PyPI predate the changes the published figures
depend on, and installing one produces different figures without reporting an
error.

```bash
git clone https://github.com/miki998/GyRAPH.git
cd GyRAPH && git checkout v1.1.0 && pip install -e . && cd ..
```

Then, from this repository:

```bash
pip install -r requirements.txt
```

Python 3.9 or newer. `requirements.txt` adds `cartopy`, which only the three
Côte d'Azur experiments need in order to draw on a map. It also names the same
GyRAPH tag, so if you would rather not clone by hand, running it on its own
installs the library too.

The version matters. `v1.1.0` is the first version in which the heat and
transport kernels are the true exponentials `exp(-αΛ_R)` and `exp(-jαΛ_I)`;
earlier ones used a first-order approximation, which moves Fig. 1 and Fig. 3.
It is also the first to carry the explicit vortex edge weights used in
Section VI-A and the `ARMAFilter` baseline (GSO-R) of Fig. 4 and Fig. 5. Check
what you have with:

```bash
python -c "import gyraph; print(gyraph.__version__)"
```

### Run experiments

```bash
# List all available experiments
python -m experiments.run --list

# Run a specific experiment
python -m experiments.run --paper paper_advection_diffusion --experiment exp_graph_filter
```

Pass `--recompute` to ignore cached intermediates and rebuild from the inputs.
Each experiment folder holds a `config/` with the input parameters, a `code/`
with the experiment itself, and a `results/` where its figures are written.

### Which experiment makes which figure

| Experiment | Produces |
|------------|----------|
| `exp_dilation-shift-cycle` | Fig. 1 |
| `exp_prototypical-vortex-graph` | Fig. 2a, 2b |
| `exp_frequency-ordering-vortex` | Fig. 2c, S.1–S.7, Table I (vortex) |
| `exp_physical-kernel` | Fig. 3, S.8 |
| `exp_temperature_graph` | Fig. 4a, 4b, S.9 |
| `exp_graph_filter` | Fig. 4c, 4d, 4e, S.10–S.15 |
| `exp_temperature_analysis` | Fig. 5, S.16, Table I (temperature) |

There are seven experiments and seven only. Each one is listed in
[experiments/paper_advection_diffusion/README.md](experiments/paper_advection_diffusion/README.md)
with the sub-experiments it contains.

### Data

The synthetic experiments — the cycle graph of Fig. 1 and the vortex graph of
Figs. 2 and 3 — build their graphs from scratch on every run and need no
downloads. That covers `exp_dilation-shift-cycle`,
`exp_prototypical-vortex-graph`, `exp_frequency-ordering-vortex` and
`exp_physical-kernel`.

The remaining three read the Côte d'Azur weather dataset. Its two raw CSVs are
1.7 GB and 3.2 GB, so they cannot live in a git repository and are not shipped
here. To run `exp_temperature_graph`, `exp_temperature_analysis` or
`exp_graph_filter`, place them at:

```
data/temperature_cotedazure_graph_data/SE2018.csv
data/temperature_cotedazure_graph_data/NW2018.csv
```

`exp_temperature_graph` derives the station dataframes and the wind-modulated
graph from those files; the other two read what it wrote. So run it first:

```bash
python -m experiments.run --paper paper_advection_diffusion --experiment exp_temperature_graph
```

### Reproducibility

Running an experiment twice gives the same figures, bit for bit. Four of the
seven draw no random numbers at all; `exp_graph_filter` and
`exp_temperature_analysis` seed their generators with a fixed value in the code.
Nothing depends on wall-clock time, dictionary iteration order or thread count.

To verify it rather than trust it:

```bash
python -m scripts.check_reproducibility
```

Each experiment is run twice, each run in a fresh interpreter and with caches
disabled, and the figures of the two runs are compared byte for byte. The script
exits non-zero if any experiment disagrees with itself, so it can be used as a
CI gate. Give it experiment names to check only some of them, and `--list` to
see the names.

The library's own properties — that the kernels are exponentials, that transport
only rotates phase, that the vortex weights sum to 2 where support and flow
overlap — are checked in `tests/test_diffusion_advection_kernels.py` in the
[GyRAPH](https://github.com/miki998/GyRAPH/) repository.

### A note on reading this code

The experiments are deliberately written as flat, linear scripts: load the
configuration, build the graph, apply the operator, draw the figure. There is no
framework to learn and no indirection to chase, which makes each file long but
means any single figure can be followed top to bottom in one sitting. Reading
`code/experiment.py` next to the corresponding section of the paper is by far
the fastest way to understand what was done, and it is the only way to see the
numerical choices — the pseudoinverse tolerance, the filter orders, the time
points — that a summary of the code will silently drop. Readers evaluating this
work are encouraged to do exactly that rather than rely on a second-hand
description of it.

### Core Module

This repository hosts the experiments. The implementation they call lives in
[GyRAPH](https://github.com/miki998/GyRAPH/), which powers the Graph
Diffusion-Advection Operator and all reproducible figures from the paper.

### License

See [LICENSE](LICENSE).
