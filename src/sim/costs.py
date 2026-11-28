"""A cost for starting each exercise (docs/simulator_spec.md, "Cost per exercise", decided 2026-11-27).

Why: the environment stress test found that starting an exercise never lowers the reward, so the agent learns to act
whenever the lockout and hourly cap allow. A cost makes "do nothing" a real choice.

The Version 1 files (env.py, effects.py, oracle.py, variants.py) are frozen (frozen_files.json), so the cost lives here and
wraps them; with all costs 0 everything is identical to the base environment.

Cost values (labeled design choice from Lakshita's one-trial-per-exercise pilot, 2026-11-27; n = 1 per exercise, rough):
  cost = FLOOR + (CEIL - FLOOR) * (1 - drop / best_drop)
  drop = the exercise's heart-rate fall in the pilot (last 3 minutes of the exercise vs that trial's own 3-minute baseline;
  a rise counts as 0); best_drop = paced breathing's drop. The exact pilot values are Lakshita's body data and stay in her
  private lab notebook; only the resulting costs are stored here (rounded drops: breathing about 15, sigh about 10, audio
  about 5, meditation and PMR about 0 or a rise). FLOOR 0.10 so no exercise is free (a cost of 0 would
  bring back the always-act loophole for that exercise); CEIL 0.41 = median positive action value in the base environment
  on the nine development people. Haptic pulse was not tested (no wristband) and gets CEIL (no measured benefit).
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = sorted(str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir() and not d.name.startswith("_"))
import effects as fx
import oracle
from env import WesadStressEnv

FLOOR, CEIL = 0.10, 0.41
# The formula above applied to the exact pilot drops (computed 2026-11-27, rounded to 2 decimals; the models were trained with these).
PILOT_COSTS = {"paced_breathing": 0.10, "physiological_sigh": 0.21, "calming_audio": 0.30, "guided_meditation": 0.41,
               "pmr": 0.41, "haptic_pulse": CEIL, "do_nothing": 0.0}
assert set(PILOT_COSTS) == set(fx.ACTIONS)


class CostEnv(WesadStressEnv):
    """WesadStressEnv where starting an exercise subtracts its cost from that step's reward."""

    def __init__(self, *args, action_costs=None, **kwargs):
        super().__init__(*args, **kwargs)
        costs = PILOT_COSTS if action_costs is None else action_costs
        self.cost_vec = np.array([float(costs.get(a, 0.0)) for a in fx.ACTIONS])
        assert self.cost_vec[0] == 0.0, "do nothing must be free"

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        cost = self.cost_vec[int(action)] if info.get("started") else 0.0
        info["action_cost"] = float(cost)
        return obs, reward - cost, term, trunc, info


def action_values(env, sid):
    """Oracle action values with the cost subtracted, so the DP verifier's best plan accounts for it."""
    V = oracle.action_values(env, sid)
    V[:, 1:] -= env.cost_vec[1:]
    return V
