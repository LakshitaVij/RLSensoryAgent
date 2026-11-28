"""Analysis for the Version 2 tests (docs/test_design.md): the agent-session bar, the mini-trial shuffle tests, and the quality checks.

Agent sessions (bar fixed 2026-10-28): (1) session 5 (all calm): at most 1 exercise; (2) in at least 3 of sessions 1 to 4, at least one exercise during a
stress block or within 10 minutes after it ends; (3) across the counted sessions, more exercises per minute in stress blocks than in calm blocks
(live minutes only). All three must hold. Mini-trials: for each exercise, a one-sided exact shuffle (permutation) test against quiet on the main outcome
(heart-rate distance from the pre-stress mean; smaller is better), luck limit 0.025 for each of the two comparisons (Lakshita, 2026-11-07); paced
versus sigh is exploratory only. Sessions are dropped when more than 20% of their minutes have no valid heart rate.
Usage:  python3.10 src/live/analysis_v2.py agent 1:logs/session_a_live.jsonl 2:logs/session_b_live.jsonl ...      (pattern:logfile)
        python3.10 src/live/analysis_v2.py trials [logs/session_*_minitrial.jsonl]
"""
import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = sorted(str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir() and not d.name.startswith("_"))
import live_engine as le

LUCK_LIMIT = 0.025
DROP_SHARE = 0.20
AFTER_STRESS_MIN = 10
STRESS_SESSIONS = (1, 3)          # counted sessions with stress blocks (decided 2026-11-11: three counted sessions, patterns 1, 3 and 5; was 1-4)
CONTROL_SESSION = 5


def load_log(path):
    return [json.loads(l) for l in open(path) if l.strip()]


# ---- agent sessions ----
def stress_blocks(pattern):
    t, out = le.BASELINE_WINDOWS, []
    for kind, length in le.PATTERNS[pattern]:
        if kind == "stress":
            out.append((t, t + length))
        t += length
    return out


def session_dropped(valid_flags):
    """valid_flags: one boolean per minute (valid heart rate). Dropped if more than 20% of the minutes are not valid."""
    return (len(valid_flags) - sum(valid_flags)) / len(valid_flags) > DROP_SHARE


def agent_bar(sessions):
    """sessions: {pattern: [decision dicts with 'minute' and 'started']} for the counted, non-dropped sessions."""
    res = {"calm_control": None, "stress_response": None, "contrast": None, "detail": {}}
    if CONTROL_SESSION in sessions:
        n5 = sum(1 for d in sessions[CONTROL_SESSION] if d["started"])
        res["calm_control"] = n5 <= 1
        res["detail"]["session5_exercises"] = n5
    hits, with_stress = 0, 0
    for p in STRESS_SESSIONS:
        if p not in sessions:
            continue
        with_stress += 1
        blocks = stress_blocks(p)
        if any(a <= d["minute"] < b + AFTER_STRESS_MIN for d in sessions[p] if d["started"] for a, b in blocks):
            hits += 1
    res["detail"]["sessions_with_stress_hit"], res["detail"]["sessions_with_stress"] = hits, with_stress
    res["stress_response"] = (hits == len(STRESS_SESSIONS)) if with_stress == len(STRESS_SESSIONS) else None      # both stress sessions must hit; needs both to be evaluated
    ex = {"stress": 0, "calm": 0}
    mins = {"stress": 0, "calm": 0}
    for p, decs in sessions.items():
        for kind, length in le.PATTERNS[p]:
            mins[kind] += length
        for d in decs:
            if d["started"]:
                k = le.block_at(p, d["minute"])
                if k in ex:
                    ex[k] += 1
    if mins["stress"] and mins["calm"]:
        rs, rc = ex["stress"] / mins["stress"], ex["calm"] / mins["calm"]
        res["contrast"] = rs > rc
        res["detail"].update(stress_rate=rs, calm_rate=rc)
    res["bar_passed"] = all(res[k] is True for k in ("calm_control", "stress_response", "contrast"))
    return res


# ---- mini-trials ----
def permutation_p(exercise, quiet):
    """One-sided exact shuffle test. Returns (gap, p): gap = mean(quiet) - mean(exercise) (positive = the exercise left the heart rate closer to its
    pre-stress level); p = share of all ways of splitting the pooled values into groups of the same sizes that give a gap at least as large."""
    a, b = np.asarray(exercise, float), np.asarray(quiet, float)
    pooled = np.concatenate([a, b])
    n, m, total = len(a), len(b), pooled.sum()
    gap = b.mean() - a.mean()
    count = tot = 0
    for idx in itertools.combinations(range(len(pooled)), n):
        sa = pooled[list(idx)].sum()
        tot += 1
        count += ((total - sa) / m - sa / n) >= gap - 1e-12
    return float(gap), count / tot


def analyze_trials(trials):
    """trials: list of {'arm', 'valid', 'outcomes': {...}}. Returns the comparisons."""
    by = {a: [t["outcomes"]["hr_distance"] for t in trials if t["valid"] and t["arm"] == a] for a in ("paced_breathing", "physiological_sigh", "quiet")}
    out = {"n": {a: len(v) for a, v in by.items()}, "comparisons": {}}
    for ex in ("paced_breathing", "physiological_sigh"):
        if by[ex] and by["quiet"]:
            gap, p = permutation_p(by[ex], by["quiet"])
            out["comparisons"][ex + "_vs_quiet"] = {"gap_bpm": gap, "p": p, "real_effect": bool(p <= LUCK_LIMIT)}
    if by["paced_breathing"] and by["physiological_sigh"]:
        gap, p = permutation_p(by["physiological_sigh"], by["paced_breathing"])       # exploratory: positive gap = sigh closer than paced
        out["comparisons"]["sigh_vs_paced (exploratory)"] = {"gap_bpm": gap, "p": p, "real_effect": None}
    sweat = {a: [t["outcomes"]["eda_distance"] for t in trials if t["valid"] and t["arm"] == a and t["outcomes"].get("eda_distance") is not None] for a in by}
    out["sweat_second_look"] = {a: (float(np.mean(v)) if v else None) for a, v in sweat.items()}
    return out


def trials_from_logs(paths):
    out = []
    for p in paths:
        for e in load_log(p):
            if e["event"] == "trial_end":
                out.append({"arm": e["arm"], "valid": e["valid"], "reason": e["reason"], "outcomes": e["outcomes"]})
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "agent":
        sessions, dropped = {}, []
        for arg in sys.argv[2:]:
            pat, path = arg.split(":", 1)
            ev = load_log(path)
            wins = [e for e in ev if e["event"] == "window"]
            valid = [e["values"]["chest_hr"] is not None for e in wins]
            if not valid or session_dropped(valid):
                dropped.append((pat, path)); continue
            sessions[int(pat)] = [e for e in ev if e["event"] == "decision"]
        print(json.dumps({"bar": agent_bar(sessions), "dropped_sessions": dropped}, indent=2))
    elif cmd == "trials":
        paths = sys.argv[2:] or sorted(glob.glob(str(Path(__file__).resolve().parents[2] / "logs" / "session_*_minitrial.jsonl")))
        tr = trials_from_logs(paths)
        print(json.dumps({"valid_trials": sum(t["valid"] for t in tr), "dropped": [(t["arm"], t["reason"]) for t in tr if not t["valid"]],
                          **analyze_trials(tr)}, indent=2))
    else:
        print(__doc__)
