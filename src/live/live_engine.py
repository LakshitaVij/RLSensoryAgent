"""Decision engine for the Version 2 laptop app (no hardware, no browser, no torch in this file).

It mirrors the simulator's bookkeeping in src/sim/env.py so the same trained policy sees the same kind of observation:
- the baseline is the first 20 one-minute windows (mean and sample spread, ddof=1, missing values skipped);
- a reading's z = (value - baseline mean) / baseline spread, clipped to +/-5; undefined or missing -> 0 (as in the env);
- the observation is the 4 readings of the latest completed window plus [lockout left / 10, actions in last hour / 4, cap flag];
- a decision every 2 minutes starting at minute 20; a started action locks out new choices for 10 minutes; at most 4 actions
  start in any rolling 60 minutes; only "do nothing" is allowed during lockout or at the cap.
Extra, app-only rule (decided by Lakshita 2026-10-28): actions the app cannot deliver (no audio file) are blocked at runtime
like the lockout is; the policy can only pick among the allowed ones. This changes the agent's choices compared with training.
The 4 readings are the hardware-matched model's inputs: chest_hr, chest_hrv_rmssd, wrist_eda_level, wrist_eda_trend
(live: finger-pulse heart rate stands in for chest_hr, HRV is missing unless trustworthy, sweat from the GSR sensor).
"""
import numpy as np
import pandas as pd

ACTIONS = ["do_nothing", "paced_breathing", "calming_audio", "pmr", "haptic_pulse", "guided_meditation", "physiological_sigh"]
FEATURES = ["chest_hr", "chest_hrv_rmssd", "wrist_eda_level", "wrist_eda_trend"]
START_MIN, STEP_MIN, BASELINE_WINDOWS = 20, 2, 20
LOCKOUT_MIN, CAP_N, CAP_WINDOW_MIN, Z_CAP = 10, 4, 60, 5.0
DELIVERABLE = {"do_nothing", "paced_breathing", "physiological_sigh", "calming_audio", "pmr", "guided_meditation"}      # actions with audio (2026-11-25: haptic has no audio form and stays blocked)

# Session patterns (minutes after the 20-minute baseline): docs/session_protocol.md
PATTERNS = {
    1: [("stress", 20), ("calm", 20)],
    2: [("calm", 20), ("stress", 20)],
    3: [("stress", 10), ("calm", 10), ("stress", 10), ("calm", 10)],
    4: [("calm", 10), ("stress", 10), ("calm", 10), ("stress", 10)],
    5: [("calm", 40)],
    # 2026-11-26: stress starts after the agent's first decision point and blocks are not multiples of the 10-minute lockout,
    # so the agent sees stressed readings before choosing (6 replaces 3, 7 replaces 1 for later sessions)
    6: [("calm", 3), ("stress", 12), ("calm", 10), ("stress", 12), ("calm", 3)],
    7: [("calm", 3), ("stress", 17), ("calm", 20)],
}


def availability_mask(deliverable=DELIVERABLE):
    return np.array([a in deliverable for a in ACTIONS], dtype=bool)


def block_at(pattern, minute):
    """'baseline', 'stress', 'calm' or 'end' for a given session minute (0-based) under a pattern."""
    if minute < BASELINE_WINDOWS:
        return "baseline"
    t = BASELINE_WINDOWS
    for kind, length in PATTERNS[pattern]:
        if minute < t + length:
            return kind
        t += length
    return "end"


class Engine:
    def __init__(self, policy, features=FEATURES, available=None):
        self.policy = policy                                  # callable (obs, mask) -> action index
        self.features = list(features)
        self.available = availability_mask() if available is None else np.asarray(available, dtype=bool)
        self.windows = []                                     # one array of readings per completed minute
        self.minute = START_MIN                               # next decision minute
        self.starts = []
        self.active = None                                    # (action name, start minute)

    # ---- readings ----
    def add_window(self, values):
        self.windows.append(np.array([values.get(f, np.nan) if values.get(f) is not None else np.nan for f in self.features], float))

    def baseline(self):
        base = pd.DataFrame(np.array(self.windows[:BASELINE_WINDOWS]))
        return base.mean().to_numpy(), base.std(ddof=1).to_numpy()

    def z(self, window):
        mean, sd = self.baseline()
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (np.asarray(window, float) - mean) / sd
        z[~np.isfinite(sd) | (sd == 0)] = np.nan
        return np.clip(z, -Z_CAP, Z_CAP)

    # ---- bookkeeping (same rules as src/sim/env.py) ----
    def lock_left(self):
        return 0 if self.active is None else max(0, self.active[1] + LOCKOUT_MIN - self.minute)

    def actions_last_hour(self):
        return sum(1 for s in self.starts if self.minute - s < CAP_WINDOW_MIN)

    def base_mask(self):
        m = np.ones(len(ACTIONS), dtype=bool)
        if self.lock_left() > 0 or self.actions_last_hour() >= CAP_N:
            m[1:] = False
        return m

    def mask(self):
        return self.base_mask() & self.available | (np.arange(len(ACTIONS)) == 0)     # do nothing is always allowed

    # ---- decisions ----
    def can_decide(self):
        return len(self.windows) >= self.minute and len(self.windows) >= BASELINE_WINDOWS

    def observation(self):
        z = np.nan_to_num(self.z(self.windows[self.minute - 1]), nan=0.0)
        n = self.actions_last_hour()
        book = [self.lock_left() / LOCKOUT_MIN, min(n, CAP_N) / CAP_N, float(n >= CAP_N)]
        return np.concatenate([z, book]).astype(np.float32)

    def decide(self):
        """Make the decision for the current minute and advance by 2 minutes. Returns a record for the log."""
        if not self.can_decide():
            raise RuntimeError("not enough completed windows to decide yet")
        obs, mask = self.observation(), self.mask()
        action = int(self.policy(obs, mask))
        if not mask[action]:
            raise ValueError(f"policy returned a blocked action {ACTIONS[action]} at minute {self.minute}")
        if self.active is not None and self.minute >= self.active[1] + LOCKOUT_MIN:
            self.active = None
        record = {"minute": self.minute, "obs": [round(float(x), 4) for x in obs], "mask": [bool(x) for x in mask],
                  "action": ACTIONS[action], "started": action != 0}
        if action != 0:
            self.starts.append(self.minute)
            self.active = (ACTIONS[action], self.minute)
        self.minute += STEP_MIN
        if self.active is not None and self.minute >= self.active[1] + LOCKOUT_MIN:
            self.active = None
        return record
