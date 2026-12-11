"""Step 9b checks: the Section 13 statistics. These need only scipy."""

import pytest

from apc.stats import holm, paired_t_less, verdict, wilcoxon_greater


def test_paired_t_matches_a_hand_calculation():
    d = [-0.010, -0.012, -0.008, -0.011, -0.009]
    r = paired_t_less(d)
    assert r["mean"] == pytest.approx(-0.010)
    assert r["sd"] == pytest.approx(0.0015811388, rel=1e-6)
    # t = -0.010 / (0.0015811 / sqrt(5)) = -14.142; one sided p with 4 df
    assert r["p"] == pytest.approx(7.3e-5, rel=0.05)
    assert r["ci95"][0] < -0.010 < r["ci95"][1] < 0


def test_paired_t_with_no_spread():
    assert paired_t_less([-0.01, -0.01])["p"] == 0.0
    assert paired_t_less([0.01, 0.01])["p"] == 1.0


def test_wilcoxon_gives_one_when_every_difference_is_zero():
    assert wilcoxon_greater([0, 0, 0, 0])["p"] == 1.0
    assert wilcoxon_greater([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])["p"] == pytest.approx(1 / 1024)


def test_holm_steps_down_and_stops_at_the_first_failure():
    out = holm({"a": 0.001, "b": 0.02, "c": 0.013, "d": 0.5})
    # thresholds by rank: 0.0125, 0.01667, 0.025, 0.05
    assert out["a"]["reject"] and out["a"]["threshold"] == pytest.approx(0.0125)
    assert out["c"]["reject"] and out["c"]["threshold"] == pytest.approx(0.05 / 3)
    assert out["b"]["reject"] and out["b"]["threshold"] == pytest.approx(0.025)
    assert not out["d"]["reject"]
    # b fails its threshold (0.03 > 0.025), so c is not rejected even though
    # 0.04 would pass its own threshold of 0.05: Holm stops at the first failure
    blocked = holm({"a": 0.001, "b": 0.03, "c": 0.04})
    assert blocked["a"]["reject"] and not blocked["b"]["reject"] and not blocked["c"]["reject"]


def test_verdict_reports_a_step_size_effect():
    seeds = 10
    big_win = [-0.02 - 0.001 * i for i in range(seeds)]
    tie = [0.001 * (i - 4.5) for i in range(seeds)]
    no_gain = [0] * seeds
    v = verdict({"bp": big_win, "pc": big_win, "nudge": big_win, "nm": tie},
                {"bp": no_gain, "pc": no_gain, "nudge": no_gain, "nm": no_gain})
    assert v["tests"]["H1 vs bp"]["win"] and not v["tests"]["H1 vs nm"]["win"]
    assert not v["h1_supported"] and v["h1_step_size_effect"]
    assert not v["h2_supported"] and not v["claim_supported"]


def test_verdict_needs_the_practical_threshold_as_well_as_significance():
    small = [-0.002 - 0.0001 * i for i in range(10)]   # significant but below 0.005
    v = verdict({c: small for c in ("bp", "pc", "nudge", "nm")},
                {c: [2] * 10 for c in ("bp", "pc", "nudge", "nm")})
    assert all(v["tests"][f"H1 vs {c}"]["reject"] for c in ("bp", "pc", "nudge", "nm"))
    assert not v["h1_supported"]
    assert v["h2_supported"] and v["claim_supported"]