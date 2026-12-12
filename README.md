# Anchored Predictive Coding

This repository tests whether blending an exact predictive coding (PC) gradient, one that equals the backpropagation (BP) gradient, with the standard PC gradient can outperform both on MNIST. The comparison controls for update size, clipping, learning rate and inference convergence.

## Methods

The study compares BP, standard PC, an exact PC anchor whose gradient equals BP, the anchored blend, weak nudge PC, and BP rescaled to the norm of the blend.

## Layout

The package code is in `src/apc`, the tests are in `tests`, experiment settings are in `configs`, and the Colab driver is in `notebooks/colab_driver.ipynb`.

## Running in Colab

Open `notebooks/colab_driver.ipynb` in Google Colab with a GPU runtime and run the cells in order. Results are written to Google Drive.

## Running the tests

```
pip install -e ".[dev]"
python -m pytest -q
```

## Status

Main study complete. Exploratory follow ups (docs/exploratory_followups.md): BP with learning rate decay, and per layer norm matched BP.

## References

1. Song, Y., Lukasiewicz, T., Xu, Z., & Bogacz, R. (2020). Can the Brain Do Backpropagation? Exact Implementation of Backpropagation in Predictive Coding Networks. NeurIPS.
2. Millidge, B., Song, Y., Salvatori, T., Lukasiewicz, T., & Bogacz, R. (2023). Backpropagation at the Infinitesimal Inference Limit of Energy-Based Models. ICLR.
3. Alonso, N., Krichmar, J., & Neftci, E. (2024). Understanding and Improving Optimization in Predictive Coding Networks. AAAI.
