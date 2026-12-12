"""The Section 13 statistics: paired tests, Holm correction and the verdict.

H1 compares test cross entropy per seed (blend minus comparator) with a one
sided paired t test; a win also needs a mean improvement of at least 0.005.
H2 compares the largest stable learning rate per seed in grid steps with a
one sided Wilcoxon signed rank test; a win also needs a mean gain of at least
one step. The eight tests are corrected together with Holm's procedure.
"""

from __future__ import annotations

import math
import statistics

from scipy import stats as sps

ALPHA = 0.05
CE_THRESHOLD = 0.005   # Section 13.5
STEP_THRESHOLD = 1.0   # Section 13.5: one grid step doubles the rate
COMPARATORS = ("bp", "pc", "nudge", "nm")


def paired_t_less(diffs: list[float]) -> dict:
    """One sided paired t test that the mean difference is below zero, with a 95% interval."""
    n = len(diffs)
    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    if sd == 0.0:
        p = 0.0 if mean < 0 else 1.0
        half = 0.0
    else:
        se = sd / math.sqrt(n)
        p = float(sps.t.cdf(mean / se, n - 1))
        half = float(sps.t.ppf(0.975, n - 1)) * se
    return {"n": n, "mean": mean, "sd": sd, "p": p, "ci95": [mean - half, mean + half]}


def paired_t_two_sided(diffs: list[float]) -> dict:
    """Two sided paired t test of a zero mean difference, with a 95% interval
    (used by the exploratory follow ups of Section 20.2)."""
    n = len(diffs)
    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    if sd == 0.0:
        return {"n": n, "mean": mean, "sd": sd, "p": 1.0 if mean == 0 else 0.0, "ci95": [mean, mean]}
    se = sd / math.sqrt(n)
    p = float(2 * sps.t.sf(abs(mean) / se, n - 1))
    half = float(sps.t.ppf(0.975, n - 1)) * se
    return {"n": n, "mean": mean, "sd": sd, "p": p, "ci95": [mean - half, mean + half]}


def wilcoxon_greater(diffs: list[float]) -> dict:
    """One sided Wilcoxon signed rank test that the differences tend to be above zero.

    Zero differences are dropped (zero_method="wilcox"); if every difference
    is zero there is no evidence of a gain and p is 1.
    """
    mean = statistics.mean(diffs)
    if all(d == 0 for d in diffs):
        return {"n": len(diffs), "mean": mean, "p": 1.0}
    p = float(sps.wilcoxon(diffs, alternative="greater", zero_method="wilcox").pvalue)
    return {"n": len(diffs), "mean": mean, "p": p}


def holm(pvalues: dict[str, float], alpha: float = ALPHA) -> dict[str, dict]:
    """Holm's step down procedure over a family of tests."""
    order = sorted(pvalues, key=pvalues.get)
    m = len(order)
    out, stopped = {}, False
    for i, name in enumerate(order):
        threshold = alpha / (m - i)
        reject = not stopped and pvalues[name] <= threshold
        stopped = stopped or not reject
        out[name] = {"p": pvalues[name], "threshold": threshold, "reject": reject}
    return out


def verdict(h1_diffs: dict[str, list[float]], h2_diffs: dict[str, list[float]]) -> dict:
    """The Section 13.6 verdict from per seed differences, blend minus each comparator.

    h1_diffs: test cross entropy differences (negative favours the blend).
    h2_diffs: largest stable rate differences in grid steps (positive favours the blend).
    """
    tests = {f"H1 vs {c}": paired_t_less(h1_diffs[c]) for c in COMPARATORS}
    tests.update({f"H2 vs {c}": wilcoxon_greater(h2_diffs[c]) for c in COMPARATORS})
    corrected = holm({name: t["p"] for name, t in tests.items()})
    for name, t in tests.items():
        t.update(corrected[name])
        threshold_met = (t["mean"] <= -CE_THRESHOLD) if name.startswith("H1") else (t["mean"] >= STEP_THRESHOLD)
        t["threshold_met"] = threshold_met
        t["win"] = t["reject"] and threshold_met
    h1_win = {c: tests[f"H1 vs {c}"]["win"] for c in COMPARATORS}
    h2_win = {c: tests[f"H2 vs {c}"]["win"] for c in COMPARATORS}

    def step_size(wins):  # Section 13.6 and H3
        return wins["bp"] and wins["pc"] and not wins["nm"]

    return {
        "tests": tests,
        "h1_supported": all(h1_win.values()),
        "h2_supported": all(h2_win.values()),
        "h1_step_size_effect": step_size(h1_win),
        "h2_step_size_effect": step_size(h2_win),
        "claim_supported": all(h1_win.values()) or all(h2_win.values()),
    }