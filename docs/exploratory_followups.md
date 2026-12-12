# Exploratory follow ups

Registered on 12 December 2026, after the main verdict and before any follow up run. The design below is copied from specification v0.8, Section 20.2, and was not changed after the runs. Results were added afterwards in the Results section.

## Purpose

The main study found no significant advantage for the anchored blend. Norm matched BP, which takes steps of the blend's length in the BP direction, had the lowest test loss, and the PC gradient shrinks during training. Both point to step size as the active ingredient. These two follow ups test that explanation. They are exploratory and cannot change the verdict of the main study.

## Common rules

- Learning rates are chosen on seeds 0 to 9 and results are reported on seeds 10 to 19.
- Only validation data is used, because the test set was already evaluated once.
- Comparisons are paired by seed with the existing confirmation runs.
- Each comparison is a two sided paired t test on validation cross entropy, with Holm correction over the five tests of A and B together, or three if B does not run.
- With ten seeds the 95% intervals are expected to span several hundredths, so these follow ups can show large differences but cannot establish that two methods are equal. Results are reported as estimates with intervals.

## A. BP with a learning rate decay schedule

BP runs with its learning rate falling over the n = 200 updates under two schedules, for update t = 1, ..., n:

- linear: `alpha_t = alpha_0 * (1 - (t - 1) / n)`
- cosine: `alpha_t = alpha_0 * 0.5 * (1 + cos(pi * (t - 1) / n))`

Each schedule sweeps `alpha_0` over the Stage B grid (0.3, doubling until every seed fails) on seeds 0 to 9. The schedule and `alpha_0` with the lowest mean validation cross entropy are kept. On seeds 10 to 19 that run is compared with three locked H1 configurations: the blend (beta 0.75, rate 2.4), norm matched BP (beta 0.75, rate 2.4) and constant rate BP (rate 1.2). If decayed BP matches the blend and norm matched BP, an ordinary schedule accounts for the blend's advantage over BP.

## B. Per layer norm matched BP

This control scales each layer of the BP gradient to that layer's length in the clipped blend:

`g_l = g_A,l * ||clip(g_beta)_l|| / ||g_A,l||`

A layer's weights and bias are taken together, and a layer whose BP gradient is below 1e-12 gets zero.

It runs only if the layers are clearly imbalanced, defined in advance as the ratio `||g_PC,l|| / ||g_A,l||` differing across layers by more than a factor of 1.5. The ratio is measured on the 10 fixed check batches with the saved weights of the H1 blend runs on seeds 10 to 19, averaged over batches and seeds. If the condition holds, the control is tuned at beta 0.75 over the Stage B grid on seeds 0 to 9. On seeds 10 to 19 it is then compared with the H1 blend and with global norm matched BP. If the blend beats it, the blend's direction carries a layer level effect. If they match, the step size explanation holds layer by layer. If the condition fails, B is recorded as not run.

## Implementation

- `RunConfig.schedule` (`constant`, `linear` or `cosine`, BP only) and `train.lr_at` give the rate at each update.
- Method `nm_layer` uses `blend.norm_matched_layer_from_parts` and `batched.seed_norm_matched_layer`.
- `apc.followups` holds the imbalance check, tuning, evaluation and comparison. `stats.paired_t_two_sided` gives the test and the interval.
- Tests are in `tests/test_followups.py`. The notebook runs the follow ups in cells 22 to 24.
- Results are saved in Google Drive under `runs/followups` (`a.json`, `b.json`, `comparison.json`).

## Results

### A. BP with a learning rate decay

Tuning on seeds 0 to 9 (best rate and mean validation cross entropy):

| Schedule | Best alpha_0 | Mean validation CE | Sweep ended |
|---|---|---|---|
| linear | 2.4 | 0.2341 | 76.8 (all seeds failed) |
| cosine | 2.4 | 0.2463 | 38.4 (all seeds failed) |

Linear decay at `alpha_0 = 2.4` was kept. All 10 seeds were stable at every rate up to 4.8 for both schedules.

On seeds 10 to 19 it reached a validation cross entropy of 0.2344 ± 0.0028 (range 0.2302 to 0.2388, all 10 seeds stable).

| Comparison (decayed BP minus reference) | Mean difference | 95% interval | p | Holm threshold | Result |
|---|---|---|---|---|---|
| vs blend, beta 0.75, rate 2.4 | −0.0519 | [−0.0952, −0.0086] | 0.024 | 0.050 | differs |
| vs norm matched BP, beta 0.75, rate 2.4 | −0.0347 | [−0.0575, −0.0120] | 0.007 | 0.025 | differs |
| vs constant rate BP, rate 1.2 | −0.0806 | [−0.1194, −0.0418] | 0.001 | 0.017 | differs |

A negative difference favours decayed BP. All three differences remain after Holm correction over three tests.

### B. Per layer norm matched BP

| Layer | 1 | 2 | 3 |
|---|---|---|---|
| Mean `||g_PC,l|| / ||g_A,l||` | 0.180 | 0.182 | 0.190 |

The largest ratio is 1.057 times the smallest, below the registered factor of 1.5, so B was recorded as not run.

## Interpretation

An ordinary linear decay on BP gives a lower validation loss than the blend, norm matched BP and constant rate BP. Its average rate over 200 updates is about 1.2, the rate chosen for constant BP, so the gain comes from taking large steps early and small steps late. A blend with a fixed rate does this only partly, through the shrinking PC gradient. The PC gradient shrinks by nearly the same factor in every layer, so the per layer control was not needed. These results support the step size explanation within the limits stated above: they are exploratory, use validation data and were registered after the verdict.