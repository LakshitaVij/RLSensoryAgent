"""The app's decision engine must keep the same bookkeeping as the simulator (src/sim/env.py). Uses real train/validation features only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = sorted(str(d) for d in (ROOT / "src").iterdir() if d.is_dir() and not d.name.startswith("_"))
import live_engine as le
from env import WesadStressEnv, usable_subjects


def _windows(sid):
    f = pd.read_csv(ROOT / "data" / "features" / f"{sid}_features.csv")
    return [{k: row[f"raw_{k}"] for k in le.FEATURES} for _, row in f.iterrows()]


def _all_allowed():
    return np.ones(len(le.ACTIONS), dtype=bool)


def test_observation_matches_the_simulator_when_nothing_is_done():
    sid = usable_subjects()["train"][0]
    env = WesadStressEnv(subjects=[sid], features=le.FEATURES)
    obs, info = env.reset(options={"subject": sid})
    eng = le.Engine(lambda o, m: 0, available=_all_allowed())
    for w in _windows(sid):
        eng.add_window(w)
    steps = 0
    while eng.can_decide():
        assert np.allclose(eng.observation(), obs, atol=1e-5), f"minute {eng.minute}"
        assert (eng.mask() == info["action_mask"]).all()
        eng.decide()
        obs, _, _, truncated, info = env.step(0)
        steps += 1
        if truncated:
            break
    assert steps > 10


def test_lockout_cap_and_mask_match_the_simulator_for_the_same_actions():
    sid = usable_subjects()["train"][1]
    env = WesadStressEnv(subjects=[sid], features=le.FEATURES)
    obs, info = env.reset(options={"subject": sid})
    script = iter([1, 0, 2, 0, 0, 0, 6, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 3, 0, 0, 0, 1, 0, 0, 0] * 3)
    chosen = []

    def scripted(o, m):
        a = next(script)
        a = a if m[a] else 0
        chosen.append(a)
        return a

    eng = le.Engine(scripted, available=_all_allowed())
    for w in _windows(sid):
        eng.add_window(w)
    for _ in range(25):
        if not eng.can_decide():
            break
        assert (eng.mask() == info["action_mask"]).all()
        assert np.allclose(eng.observation()[-3:], obs[-3:])             # lockout left, actions in last hour, cap flag
        eng.decide()
        obs, _, _, truncated, info = env.step(chosen[-1])
        if truncated:
            break
    assert sum(1 for a in chosen if a != 0) >= 3


def test_blocked_actions_are_never_chosen_even_if_the_policy_asks():
    eng = le.Engine(lambda o, m: 4)                                       # haptic pulse is not deliverable (no wristband)
    for _ in range(25):
        eng.add_window({k: 1.0 for k in le.FEATURES})
    assert eng.mask().tolist() == [True, True, True, True, False, True, True]
    with pytest.raises(ValueError):
        eng.decide()


def test_missing_readings_become_zero_and_hrv_can_be_absent():
    eng = le.Engine(lambda o, m: 0)
    rng = np.random.default_rng(0)
    for i in range(30):
        eng.add_window({"chest_hr": 60 + rng.normal(), "wrist_eda_level": 1 + 0.01 * rng.normal(), "wrist_eda_trend": 0.001 * rng.normal()})
    obs = eng.observation()
    assert obs[1] == 0.0 and np.isfinite(obs).all() and np.abs(obs[:4]).max() <= le.Z_CAP


def test_session_patterns_cover_forty_minutes_after_the_baseline():
    for p, blocks in le.PATTERNS.items():
        assert sum(length for _, length in blocks) == 40
        assert le.block_at(p, 0) == "baseline" and le.block_at(p, 19) == "baseline" and le.block_at(p, 60) == "end"


def test_engine_file_reads_no_held_out_data():
    text = (ROOT / "src" / "live" / "live_engine.py").read_text()
    assert "heldout" not in text and "splits.json" not in text
