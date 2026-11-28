"""Mini-trial design (docs/test_design.md section G): no agent. After a mild stress task, a coin flip decides whether the next 5 minutes are
paced-breathing audio, physiological-sigh audio, or quiet sitting; the arms are compared within one person.
Trial timeline (minutes from trial start; Lakshita, 2026-11-07): 0-3 rest (pre-stress baseline), 3-5 counting backwards from 2023 in steps of 17,
5-10 the arm, 10-13 rest (outcome window). One heart-rate reading per completed minute, so windows 0-2 are the baseline and windows 10-12 the outcome.
Main outcome: heart-rate distance from the pre-stress mean over the outcome window (smaller = closer to the pre-stress level = better recovery).
Arms are drawn in blocks of 3 (each arm once per block, random order) before the first trial and stored in a schedule file; an invalid trial is
dropped, listed with its reason, and replaced later by a new trial of the same arm.
"""
import json
import random
from pathlib import Path

import numpy as np

import os

ARMS = ("paced_breathing", "physiological_sigh", "quiet")
# MINITRIAL_SHORT=1 (pilot only, Lakshita 2026-11-27): no closing rest; trial = baseline 3, stress 2, arm 5 (10 min) and the outcome
# window is the last 3 minutes of the arm (windows 7-9). The 24-trial study keeps the default 13-minute design.
SHORT = os.environ.get("MINITRIAL_SHORT") == "1"
PHASES = (("rest", 3), ("stress", 2), ("arm", 5)) if SHORT else (("rest", 3), ("stress", 2), ("arm", 5), ("rest_end", 3))
TRIAL_MIN = sum(m for _, m in PHASES)                     # 13 (10 when SHORT)
ARM_START_MIN = 5
BASELINE_WINDOWS, OUTCOME_WINDOWS = (0, 1, 2), ((7, 8, 9) if SHORT else (10, 11, 12))
N_BLOCKS = 8                      # 8 blocks of 3 = 24 trials, 8 per arm (decided 2026-11-11; was 10 blocks = 30)


def make_schedule(n_blocks=N_BLOCKS, seed=None):
    rng = random.Random(seed)
    arms = []
    for _ in range(n_blocks):
        block = list(ARMS)
        rng.shuffle(block)
        arms += block
    return arms


def phase_at(elapsed_s):
    """(phase name, seconds left in that phase); ('done', 0) after the trial."""
    t = 0.0
    for name, minutes in PHASES:
        if elapsed_s < t + minutes * 60:
            return name, t + minutes * 60 - elapsed_s
        t += minutes * 60
    return "done", 0.0


def trial_outcomes(hr, eda=None):
    """hr: the 13 per-minute heart rates of one trial (None = no valid reading). None if any baseline or outcome window is missing.
    Returns the pre-stress mean, the outcome-window mean and their distance (main outcome); the sweat distance when eda (level per minute) is complete."""
    need = BASELINE_WINDOWS + OUTCOME_WINDOWS
    if len(hr) < TRIAL_MIN or any(hr[i] is None for i in need):
        return None
    base = float(np.mean([hr[i] for i in BASELINE_WINDOWS]))
    out = float(np.mean([hr[i] for i in OUTCOME_WINDOWS]))
    res = {"hr_baseline": base, "hr_outcome": out, "hr_distance": abs(out - base)}
    if eda is not None and len(eda) >= TRIAL_MIN and all(eda[i] is not None for i in need):
        res["eda_distance"] = abs(float(np.mean([eda[i] for i in OUTCOME_WINDOWS])) - float(np.mean([eda[i] for i in BASELINE_WINDOWS])))
    return res


class Schedule:
    """The stored list of trials: {"seed", "trials": [{"n", "arm", "status": pending|valid|invalid, "reason", "replacement_for"}]}."""

    def __init__(self, path, data):
        self.path, self.data = Path(path), data

    @classmethod
    def load_or_create(cls, path, seed=None, n_blocks=N_BLOCKS):
        path = Path(path)
        if path.exists():
            return cls(path, json.loads(path.read_text()))
        seed = random.SystemRandom().randrange(2**31) if seed is None else seed
        data = {"seed": seed, "trials": [{"n": i + 1, "arm": a, "status": "pending", "reason": None, "replacement_for": None}
                                         for i, a in enumerate(make_schedule(n_blocks, seed))]}
        s = cls(path, data)
        s.save()
        return s

    def save(self):
        self.path.parent.mkdir(exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2))

    def next_pending(self):
        return next((t for t in self.data["trials"] if t["status"] == "pending"), None)

    def mark(self, n, status, reason=None):
        t = next(x for x in self.data["trials"] if x["n"] == n)
        t["status"], t["reason"] = status, reason
        if status == "invalid":                                        # replaced later by a new trial of the same arm
            self.data["trials"].append({"n": len(self.data["trials"]) + 1, "arm": t["arm"], "status": "pending", "reason": None, "replacement_for": n})
        self.save()

    def counts(self):
        c = {"valid": 0, "invalid": 0, "pending": 0}
        for t in self.data["trials"]:
            c[t["status"]] += 1
        return c
