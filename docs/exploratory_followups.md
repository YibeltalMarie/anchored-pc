# Exploratory follow ups

Registered on 12 December 2026, after the Stage B verdict and before any of these runs. They test the step size explanation of the main result and cannot change its verdict.

## Shared rules

Learning rates are chosen on seeds 0 to 9 and results are reported on seeds 10 to 19, using validation data only, because the test set has already been evaluated once. Comparisons are paired by seed against the existing confirmation runs, with two sided paired t tests and Holm correction over the five tests of A and B together. With ten seeds the 95% intervals are expected to span several hundredths, so these follow ups can show large differences but cannot establish that two methods are equal.

## A. BP with a learning rate decay schedule

BP with its learning rate falling over the n = 200 updates, under two schedules for update t = 1, ..., n:

* linear: alpha_t = alpha_0 (1 - (t - 1) / n)
* cosine: alpha_t = alpha_0 * 0.5 (1 + cos(pi (t - 1) / n))

Each schedule sweeps alpha_0 over the Stage B grid on seeds 0 to 9, and the schedule and alpha_0 with the lowest mean validation cross entropy are kept. On seeds 10 to 19 that run is compared with the H1 blend (beta 0.75, rate 2.4), norm matched BP (beta 0.75, rate 2.4) and constant rate BP (rate 1.2).

## B. Per layer norm matched BP

Each layer of the BP gradient is scaled to that layer's length in the clipped blend, with a layer's weights and bias taken together, and a layer whose BP gradient is below 1e-12 gets zero. It runs only if the ratio of PC to BP gradient length differs across layers by more than a factor of 1.5, measured on the 10 fixed check batches with the saved weights of the H1 blend runs on seeds 10 to 19. If the condition holds, it is tuned at beta 0.75 over the Stage B grid on seeds 0 to 9 and compared on seeds 10 to 19 with the H1 blend and with global norm matched BP. If the condition fails, B is recorded as not run.