# Paper 1: Graph Diffusion-Advection Operator for Directed Graph Signal Processing

## Title

Graph Diffusion-Advection Operator for Directed Graph Signal Processing

## Authors

- Chun Hei Michael Chan (EPFL - MIPLab)

## Summary

This paper introduces a framework for signal processing on directed graphs
built on the graph diffusion-advection operator. The operator factorises into a
diffusion part `L°` and an advection (transport) part `L↑` that share one
eigenbasis, so the two processes can be parametrised, ordered and filtered
independently.

Key contributions:

1. The diffusion-advection operator for directed graphs, and the factorisation
   `g_t(L) = g_t(L°) g_t(L↑)` into a heat kernel and a transport kernel.
2. An ordering of the directed graph spectrum by the modulus and the argument
   of the eigenvalues, giving a usable notion of frequency on a digraph.
3. Sum (GS) and ratio (GR) graph filters built from `L°` and `L↑` separately,
   which approximate a target response at lower order than the usual designs.

## Experiments and the figures they produce

Every figure in the paper and in the supplementary material comes from one of
the experiments below. There is nothing else to run.

| Experiment | Produces |
|------------|----------|
| [exp_dilation-shift-cycle](exp_dilation-shift-cycle/README.md) | **Fig. 1** — heat and transport kernels on a cycle graph |
| [exp_prototypical-vortex-graph](exp_prototypical-vortex-graph/README.md) | **Fig. 2a, 2b** — vortex field and vortex graph |
| [exp_frequency-ordering-vortex](exp_frequency-ordering-vortex/README.md) | **Fig. 2c**, **S.1–S.7**, vortex row of **Table I** — frequency orderings |
| [exp_physical-kernel](exp_physical-kernel/README.md) | **Fig. 3**, **S.8** — diffused and transported signals, phase response, energy |
| [exp_temperature_graph](exp_temperature_graph/README.md) | **Fig. 4a, 4b**, **S.9** — wind field and temperature graph |
| [exp_graph_filter](exp_graph_filter/README.md) | **Fig. 4c, 4d, 4e**, **S.10–S.15** — ideal filter approximation |
| [exp_temperature_analysis](exp_temperature_analysis/README.md) | **Fig. 5**, **S.16**, temperature row of **Table I** — temperature regression |

Run one of them with:

```bash
python -m experiments.run --paper paper_advection_diffusion --experiment exp_dilation-shift-cycle
```

Add `--recompute` to ignore any cached intermediate and rebuild everything from
the inputs. Each experiment reads its parameters from `config/config.json` in
its own folder and writes its figures to `results/`.

## Data

Five of the seven experiments need nothing but the code: the cycle graph and the
vortex graph are built from scratch each run. The two temperature experiments
(`exp_temperature_graph`, `exp_temperature_analysis`) and `exp_graph_filter` read
the Côte d'Azur weather dataset, which is far too large to distribute in a git
repository and is therefore not included here. See the "Data" section of the
repository README for what to place where.

## Reproducibility

The seven experiments are deterministic. Five draw no random numbers at all;
`exp_graph_filter` and `exp_temperature_analysis` draw from generators seeded
with a fixed value in the code, so repeated runs agree exactly. To check this
rather than take it on trust:

```bash
python -m scripts.check_reproducibility
```

That runs every experiment twice in a fresh interpreter, with caches disabled,
and compares the figures byte for byte.

## Citation

```bibtex
@software{chan2026gyraph,
  author = {Chan, Chun Hei Michael},
  title = {Gyraph: Directed Graph Signal Processing Framework},
  year = {2026},
  url = {https://github.com/miki998/GyRAPH},
  version = {1.1.0}
}
```
