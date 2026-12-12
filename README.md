# Anchored Predictive Coding

This repository tests whether blending an exact predictive coding (PC) gradient, which equals the backpropagation (BP) gradient, with the standard PC gradient can outperform both on MNIST. The comparison controls for update size, clipping, learning rate and inference convergence. Every method was implemented from its definition, with no reference code.

## Methods

The study compares BP, standard PC, an exact PC anchor whose gradient equals BP, the anchored blend, weak nudge PC, and BP rescaled to the length of the clipped blend (norm matched BP). All methods train a 784, 128, 64, 10 tanh network with plain SGD, batch size 128, global clipping at 0.917 and 200 updates. PC inference uses step size 0.1 and 200 steps.

## Results

Settings were tuned on seeds 0 to 9 with validation data, locked in `configs/selection.yaml`, and confirmed on seeds 10 to 19. The test set was evaluated once.

| Method (locked setting) | Test cross entropy, mean ± sd |
|---|---|
| Blend, beta 0.75, rate 2.4 | 0.2772 ± 0.0649 |
| BP, rate 1.2 | 0.3093 ± 0.0523 |
| Standard PC, rate 2.4 | 0.2747 ± 0.0350 |
| Weak nudge, lambda 0.1, rate 1.2 | 0.3180 ± 0.0681 |
| Norm matched BP, beta 0.75, rate 2.4 | 0.2657 ± 0.0307 |

None of the eight prespecified tests (lower test loss and higher stable learning rate, each against four comparators) was significant after Holm correction, so the claim that a blend outperforms the comparators is not supported in this setting. The PC gradient shrinks during training, so a blend behaves like BP with a built in learning rate decay. An exploratory follow up supports this: BP with a linear learning rate decay reached a validation cross entropy of 0.2344, lower than the blend, norm matched BP and constant rate BP. See `docs/exploratory_followups.md`.

## Documents

The research specification fixed the design, decision rules and follow ups before each stage ran, and records each result next to its plan. The final report presents the full study in order.

- [Research specification v1.0](https://drive.google.com/file/d/1VD_p6KswUSskWTkbtBJM4_SyMBU2S3VV/view?usp=sharing)
- [Final report](https://drive.google.com/file/d/1gDlLwkFq9qXpid8dAM_krTagtol0-9EE/view?usp=sharing)
- [Exploratory follow ups](docs/exploratory_followups.md)

| Path | Contents |
|---|---|
| `src/apc` | Methods, training, tuning, confirmation, statistics and follow ups |
| `tests` | Test suite; the notebook runs it before every experiment and stops on any failure |
| `configs` | Locked settings: inference, calibration and Stage B selection |
| `notebooks/colab_driver.ipynb` | Colab driver for every stage, in order |
| `docs` | Registered exploratory follow ups and their results |

## Running

Open `notebooks/colab_driver.ipynb` in Google Colab and run the cells in order. A GPU runtime is much faster, but every stage also runs on CPU. Results are written to Google Drive, and finished runs are skipped when a cell runs again.

To run the tests locally:

```
pip install -e ".[dev]"
python -m pytest -q
```

## Reproducibility

Seeds, the data split, initial weights and batch order are fixed, and deterministic kernels are enabled. Each run saves its configuration, log, result and environment record (device and software versions). Version 1.0 is tagged `v1.0`.



## References

1. Song, Y., Lukasiewicz, T., Xu, Z., & Bogacz, R. (2020). Can the Brain Do Backpropagation? Exact Implementation of Backpropagation in Predictive Coding Networks. NeurIPS.
2. Millidge, B., Song, Y., Salvatori, T., Lukasiewicz, T., & Bogacz, R. (2023). Backpropagation at the Infinitesimal Inference Limit of Energy-Based Models. ICLR.
3. Alonso, N., Krichmar, J., & Neftci, E. (2024). Understanding and Improving Optimization in Predictive Coding Networks. AAAI.