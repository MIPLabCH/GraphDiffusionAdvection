# Experiment: Frequency Ordering Advection-Diffusion Vortex

Produces **Fig. 2c**, supplementary **S.1**-**S.7**, and the vortex row of supplementary **Table I**.

## Sub-experiments

| Sub-experiment | Description |
|----------------|-------------|
| `run_experiment1` | Plots the spectrum of the operator in the complex plane, coloured by the directed variation of each eigenvector |
| `run_experiment2` | Plots smoothness measures (DV, TV, Real, Imaginary) versus angle and amplitude across graph harmonics |
| `run_experiment3` | Compares frequency orderings and smoothness profiles for angular and radial harmonic decompositions |
| `run_experiment4` | Visualizes frequency-ordered eigenvector images sorted by different smoothness criteria |
| `run_experiment5` | Shows the first 50 eigenvectors of six orderings, **one figure per ordering**: real part, imaginary part, argument, modulus, and the diffusion / advection dominated eigenvectors ranked by modulus |

## Interactive spectrum

`run_experiment1` is interactive when the figure is opened in a normal
matplotlib window (i.e. run the experiment as a script, not with a headless
backend such as `Agg`). Hovering the mouse over an eigenvalue marks it with a
red ring and shows a thumbnail of the real part of its eigenvector, laid out as
a square image in the same way as the pictures in `run_experiment4`. The
thumbnail is only a screen aid: the figure saved to `results/` is the plain
scatter plot.

## Eigenvector galleries

`run_experiment5` returns a dictionary of file name to figure rather than a
single figure, so each ordering is saved on its own and can be opened full
screen:

```
results/eigenvectors_real_part.png
results/eigenvectors_imaginary_part.png
results/eigenvectors_argument.png
results/eigenvectors_modulus.png
results/eigenvectors_diffusion_dominated_by_modulus.png
results/eigenvectors_advection_dominated_by_modulus.png
```

Pass `n_show` and `n_cols` to change how many eigenvectors are drawn and how
wide the grid is, for example `run_experiment5(n_show=100, n_cols=10)`.

## Advection and diffusion dominated eigenvectors

`run_experiment5` splits the spectrum into its two physical regimes with the
operator's `process_dominance` test: an eigenvector is *advection dominated*
when it is carried mostly by transport around the vortex, and *diffusion
dominated* when it is carried mostly by spreading out. The test is controlled
by two numbers in `config/config.json`:

| Key | Meaning |
|-----|---------|
| `dominance_alpha` | Weight of the imaginary-over-real ratio in the split function |
| `dominance_beta` | Overall weight of the split function |

Raising either one moves more eigenvectors into the advection group. With the
default `alpha = 2`, `beta = 8` the spectrum splits into 184 advection
dominated and 2316 diffusion dominated eigenvectors. These are the same two
numbers used for the red split curve drawn in `run_experiment1`, so if you
change the curve there, change them here too.
