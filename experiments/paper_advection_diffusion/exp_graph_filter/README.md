# Experiment: Novel Graph Filter

Produces **Fig. 4c**, **Fig. 4d**, **Fig. 4e** and supplementary **S.10**-**S.15**.

## Sub-experiments

| Sub-experiment | Description |
|----------------|-------------|
| `run_experiment_all_windows` | Runs graph filter polynomial approximation for multiple spectral windows (ideal lowpass radial/angular, ideal shift, random shift, Hilbert shift) and collects results |
| `run_experiment` | Approximates a given spectral window using GSO, GA-GD, and GQ-AD polynomial filters and plots the frequency response (magnitude and phase) |

## ARMA filter

Alongside the polynomial filters, the plots include an `ARMAFilter`
(`gyraph.filters.ARMAFilter`), which approximates the desired response with a
*ratio* of two polynomials in the shift operator rather than a single one:

```
              b_0 + b_1 λ + ... + b_Q λ^Q
response(λ) = ───────────────────────────
              a_0 + a_1 λ + ... + a_P λ^P
```

It follows J. Liu, E. Isufi and G. Leus, *Filter Design for Autoregressive
Moving Average Graph Filters*, IEEE TSIPN 5(1):47-60, 2019, and works on
undirected and directed graphs alike. It is called exactly like the other
filters, so it can be dropped into any code written for them:

```python
vdm, coefs = self.ARMA_filter.get_polynomial_coefficients(window, order, rcond=1e-10)
prediction = vdm @ coefs
```

Set `"show_arma"` to `false` in `config/config.json` to leave the curve out of
the figures. The `approx_order` budget is split evenly between the two
polynomials (P = Q = `approx_order` / 2); the paper notes that some splits
behave better than others for a given response, so `ARMAFilter` also accepts
`denominator_order` and `numerator_order` to set them by hand.
