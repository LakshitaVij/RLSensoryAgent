"""Exploratory fix after the cost failed its shadow test (2026-11-27; labeled design choices, chosen AFTER seeing the verifier check).

Finding: even inside each person's calm 20-minute baseline, paced breathing is worth +0.52 after its cost (positive every time),
because the reward counts ordinary baseline wobble (|z| about 1) as distance to fix. So an exercise always looks useful.

Two changes on top of costs.CostEnv (frozen Version 1 files untouched):
- dead zone: a signal's distance counts only beyond DEAD baseline spreads: max(|z| - DEAD, 0). Verifier check (nine development
  people): with DEAD = 2 no exercise is worth starting in baseline minutes (was 100%), and 54% of moments after minute 20 still are.
- calm starts (training only): episodes start at minute 2, inside the baseline, so the agent also sees calm stretches.
Not a paper-sourced setting: a labeled, exploratory design choice. The DP verifier is not adapted yet (no fraction-of-best score).
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = sorted(str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir() and not d.name.startswith("_"))
import effects as fx
from costs import CostEnv
from env import STEP_MIN

DEAD = float(__import__("os").environ.get("DEAD_ZONE", "2"))
# COST_SCALE (2026-11-27): the pilot costs were sized to the OLD reward's median positive action value (0.41). Under the dead-zone-2
# reward that median is 0.247 (nine development people), so the same rule gives costs x 0.6 (0.247 / 0.41). Default 1 = unscaled.
COST_SCALE = float(__import__("os").environ.get("COST_SCALE", "1"))
CALM_START_MIN = 2


class CalmFixEnv(CostEnv):
    def __init__(self, *args, dead=None, calm_start=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.dead = DEAD if dead is None else dead
        self.cost_vec = self.cost_vec * COST_SCALE
        self.calm_start = calm_start

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        if self.calm_start and not self.random_start:
            self.minute = CALM_START_MIN
            obs, n = self._obs()
            info = self._info(obs_nan=n)
        return obs, info

    def step(self, action):
        # same bookkeeping as WesadStressEnv.step, with the dead-zone distance and the cost
        action = int(action)
        if not self._mask()[action]:
            raise ValueError(f"action {action} is masked at minute {self.minute}")
        if self.active is not None and self.minute >= self.active[1] + fx.LOCKOUT_MIN:
            self.active = None
        started = action != 0
        if started:
            self.starts.append(self.minute)
            self.active = (fx.ACTIONS[action], self.minute)
        d = self.data[self.sid]
        gain = {sig: 0.0 for sig in fx.WEIGHTS}
        windows = [self.minute + k for k in range(STEP_MIN)]
        for w in windows:
            zr, zs = self._z(d["raw"][w]), self._z(self._sim_row(w))
            for sig in fx.WEIGHTS:
                j = self.idx[fx.REWARD_FEATURE[sig]]
                if np.isfinite(zr[j]) and np.isfinite(zs[j]):
                    gain[sig] += (max(abs(zr[j]) - self.dead, 0) - max(abs(zs[j]) - self.dead, 0)) / len(windows)
        cost = self.cost_vec[action] if started else 0.0
        reward = float(sum(self.weights[s] * gain[s] for s in gain)) - cost
        self.minute += STEP_MIN
        if self.active is not None and self.minute >= self.active[1] + fx.LOCKOUT_MIN:
            self.active = None
        truncated = self.minute + STEP_MIN > d["raw"].shape[0]
        obs, nan_count = self._obs()
        return obs, reward, False, truncated, self._info(gain=gain, started=started, obs_nan=nan_count, action_cost=float(cost))
