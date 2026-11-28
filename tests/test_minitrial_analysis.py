"""Tests A8 and A9: the mini-trial scheduler and the analysis scripts, against hand calculations (explicit small numbers, no recordings)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = sorted(str(d) for d in (ROOT / "src").iterdir() if d.is_dir() and not d.name.startswith("_"))
import analysis_v2 as an
import minitrial as mt


def test_a8_schedule_blocks_of_three_each_arm_once_and_reproducible():
    s = mt.make_schedule(8, seed=7)
    assert len(s) == 24 and s == mt.make_schedule(8, seed=7) and s != mt.make_schedule(8, seed=8)
    for i in range(0, 24, 3):
        assert sorted(s[i:i + 3]) == sorted(mt.ARMS)


def test_a8_stored_schedule_replaces_an_invalid_trial_with_the_same_arm(tmp_path):
    sch = mt.Schedule.load_or_create(tmp_path / "s.json", seed=1)
    first = sch.next_pending()
    sch.mark(first["n"], "invalid", "lead-off")
    assert sch.counts() == {"valid": 0, "invalid": 1, "pending": 24}
    assert sch.data["trials"][-1]["arm"] == first["arm"] and sch.data["trials"][-1]["replacement_for"] == first["n"]
    again = mt.Schedule.load_or_create(tmp_path / "s.json")                      # reloads the same stored arms
    assert again.data == sch.data and again.next_pending()["n"] == 2


def test_a8_phase_boundaries():
    assert mt.phase_at(0) == ("rest", 180) and mt.phase_at(180)[0] == "stress" and mt.phase_at(300)[0] == "arm"
    assert mt.phase_at(600)[0] == "rest_end" and mt.phase_at(780) == ("done", 0.0)


def test_a9_trial_outcome_hand_calculation():
    hr = [70, 72, 74, 90, 95, 88, 86, 84, 82, 80, 75, 77, 79]       # baseline minutes 0-2 average 72; outcome minutes 10-12 average 77
    o = mt.trial_outcomes(hr)
    assert o["hr_baseline"] == 72 and o["hr_outcome"] == 77 and o["hr_distance"] == 5
    hr[11] = None
    assert mt.trial_outcomes(hr) is None                                          # a missing outcome minute makes the trial invalid
    assert "eda_distance" not in mt.trial_outcomes([70, 72, 74] + [80] * 7 + [75, 77, 79])


def test_a9_permutation_test_hand_calculation():
    gap, p = an.permutation_p([1, 2], [3, 4])               # splits of {1,2,3,4} into 2+2: diffs 2,1,0,0,-1,-2 -> only 2 reaches the observed gap of 2
    assert gap == 2 and p == pytest.approx(1 / 6)
    gap, p = an.permutation_p([3, 4], [1, 2])               # the exercise left the heart rate FARTHER from baseline: not a benefit
    assert gap == -2 and p == pytest.approx(1.0)


def test_a9_agent_bar_hand_cases():
    d = lambda minute, started=True: {"minute": minute, "started": started}
    good = {1: [d(22)], 3: [d(42)], 5: [d(30)]}      # stress blocks: s1 20-40, s3 20-30 and 40-50 (three counted sessions: patterns 1, 3, 5); stress 2 exercises in 40 min, calm 1 in 80 min
    r = an.agent_bar(good)
    assert r["calm_control"] and r["stress_response"] and r["contrast"] and r["bar_passed"]
    assert r["detail"]["session5_exercises"] == 1
    bad = {1: [d(22)], 3: [d(24, False)], 5: [d(30), d(42)]}
    r = an.agent_bar(bad)
    assert r["calm_control"] is False and r["bar_passed"] is False
    assert r["detail"]["sessions_with_stress_hit"] == 1 and r["stress_response"] is False      # session 1 hits; session 3 (exercise not started) misses, so both-must-hit fails


def test_a9_after_stress_window_and_drop_rule():
    d = lambda minute: {"minute": minute, "started": True}
    # session 1: stress 20-40, so minute 49 is within 10 minutes after it ends, minute 50 is not
    assert an.agent_bar({1: [d(49)], 3: [], 5: []})["detail"]["sessions_with_stress_hit"] == 1
    assert an.agent_bar({1: [d(50)], 3: [], 5: []})["detail"]["sessions_with_stress_hit"] == 0
    assert an.session_dropped([True] * 47 + [False] * 13) is True and an.session_dropped([True] * 48 + [False] * 12) is False


def test_a9_trial_analysis_groups_and_threshold():
    mk = lambda arm, v: {"arm": arm, "valid": True, "outcomes": {"hr_distance": v}}
    trials = [mk("paced_breathing", v) for v in (1, 2, 3)] + [mk("quiet", v) for v in (7, 8, 9)] + [mk("physiological_sigh", 5)]
    out = an.analyze_trials(trials)
    c = out["comparisons"]["paced_breathing_vs_quiet"]
    assert c["gap_bpm"] == 6 and c["p"] == pytest.approx(1 / 20)                    # C(6,3) = 20 splits; only the exact split reaches a gap of 6
    assert c["real_effect"] is False                                                # 0.05 is not below the 0.025 limit
