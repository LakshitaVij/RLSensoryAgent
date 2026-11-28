"""Tests for src/sim/costs.py on real train/validation files (no synthetic data)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = sorted(str(d) for d in (Path(__file__).resolve().parent.parent / "src").iterdir() if d.is_dir() and not d.name.startswith("_"))
import costs
import effects as fx
import oracle
from env import WesadStressEnv, usable_subjects

ALL = sum(usable_subjects().values(), [])


def test_pilot_cost_values():
    assert costs.PILOT_COSTS == {"paced_breathing": 0.10, "physiological_sigh": 0.21, "calming_audio": 0.30,
                                 "guided_meditation": 0.41, "pmr": 0.41, "haptic_pulse": 0.41, "do_nothing": 0.0}


def test_zero_cost_equals_base_env():
    sid = ALL[0]
    base, zero = WesadStressEnv(subjects=[sid]), costs.CostEnv(subjects=[sid], action_costs={a: 0.0 for a in fx.ACTIONS})
    assert np.allclose(oracle.action_values(base, sid), costs.action_values(zero, sid))


def test_cost_charged_once_at_start():
    sid = ALL[0]
    base, env = WesadStressEnv(subjects=[sid]), costs.CostEnv(subjects=[sid])
    base.reset(options={"subject": sid}); env.reset(options={"subject": sid})
    a = fx.ACTIONS.index("calming_audio")
    _, r0, *_ = base.step(a); _, r1, _, _, info = env.step(a)
    assert r0 - r1 == pytest.approx(0.30) and info["action_cost"] == pytest.approx(0.30)
    _, r0, *_ = base.step(0); _, r1, _, _, info = env.step(0)       # still running: no second charge
    assert r0 == pytest.approx(r1) and info["action_cost"] == 0.0


def test_dp_plan_with_cost_replayed_gives_exactly_the_best_score():
    env = costs.CostEnv(subjects=ALL)
    for sid in ALL:
        best, plan = oracle.optimal_plan(costs.action_values(env, sid))
        env.reset(options={"subject": sid})
        total, i = 0.0, 0
        while True:
            _, r, term, trunc, _ = env.step(plan.get(i, 0))
            total += r
            i += 1
            if term or trunc:
                break
        assert total == pytest.approx(best, abs=1e-9)
