"""Shadow mode on a real session (evaluation tooling, not the PPO).

Replays the one-minute readings logged in a live session through the same decision engine (src/live/live_engine.py)
with several policies. Only the deployed agent actually acted during the session; the others are "what would it
have chosen" on the same readings, so this compares behavior and timing, never effects. The deployed agent is
re-run too: its replayed decisions must equal the logged ones (a reproducibility check).
Block labels are the planned pattern; whether the stress task was really done is noted in docs/test_design.md.

Usage (project root):  python3.10 src/eval/shadow_eval.py logs/session_<stamp>_live.jsonl [--seeds 20]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = sorted(str(d) for d in (ROOT / "src").iterdir() if d.is_dir() and not d.name.startswith("_"))
sys.path.insert(0, str(ROOT))
import live_engine as le

MODEL = ROOT / "models" / "final_4reading_seed42.pt"
BREATH = le.ACTIONS.index("paced_breathing")


def replay(windows, policy):
    eng = le.Engine(policy)
    recs = []
    for w in windows:
        eng.add_window(w)
        while eng.can_decide() and eng.minute <= len(windows) - le.STEP_MIN:
            recs.append(eng.decide())
    return recs


def rule_any(t):
    return lambda obs, mask: BREATH if mask[BREATH] and (obs[0] > t or obs[1] < -t or obs[2] > t) else 0


def summarize(recs, pattern):
    started = [r for r in recs if r["started"]]
    by = {"stress": 0, "calm": 0}
    mins = {"stress": 0, "calm": 0}
    for r in recs:
        b = le.block_at(pattern, r["minute"])
        if b in mins:
            mins[b] += le.STEP_MIN
    for r in started:
        b = le.block_at(pattern, r["minute"])
        if b in by:
            by[b] += 1
    return {"exercises": len(started), "at_minutes": [(r["minute"], r["action"]) for r in started],
            "in_stress": by["stress"], "in_calm": by["calm"],
            "per_hour_stress": 60 * by["stress"] / mins["stress"] if mins["stress"] else None,
            "per_hour_calm": 60 * by["calm"] / mins["calm"] if mins["calm"] else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()
    ev = [json.loads(l) for l in open(args.log)]
    meta = next(e for e in ev if e["event"] == "meta")
    pattern = meta["pattern"]
    windows = [e["values"] for e in ev if e["event"] == "window"]
    logged = [e for e in ev if e["event"] == "decision"]

    import policy_choice
    choice, seed = meta.get("choice", "top"), meta.get("choice_seed")
    ppo = policy_choice.make_policy(MODEL, le.FEATURES, choice, seed)            # same mode and seed as the live session
    pols = {f"deployed PPO (re-run, {choice})": policy_choice.make_policy(MODEL, le.FEATURES, choice, seed), "always breathing when allowed": lambda o, m: BREATH if m[BREATH] else 0,
            "rule: breathing if any reading > 1 spread": rule_any(1.0), "rule: breathing if any reading > 2 spreads": rule_any(2.0),
            "do nothing": lambda o, m: 0}
    out = {"log": args.log, "pattern": pattern, "minutes": len(windows), "policies": {}}
    re_run = replay(windows, ppo)
    same = [(a["minute"], a["action"]) for a in re_run] == [(b["minute"], b["action"]) for b in logged]
    out["reproducible"] = same
    print(f"{Path(args.log).name}: pattern {pattern}, {len(windows)} minutes, {len(logged)} logged decisions")
    print(f"Reproducibility: re-running the deployed agent on the logged readings gives the logged decisions: {'YES' if same else 'NO'}")
    for name, p in pols.items():
        s = summarize(replay(windows, p), pattern)
        out["policies"][name] = s
        print(f"  {name:44s} exercises {s['exercises']}  stress {s['in_stress']}  calm {s['in_calm']}  at {s['at_minutes']}")
    rs = []
    for seed in range(args.seeds):
        r = np.random.default_rng(seed)
        rs.append(summarize(replay(windows, lambda o, m, r=r: int(r.choice(np.flatnonzero(m)))), pattern))
    out["policies"][f"random allowed (mean of {args.seeds})"] = {k: float(np.mean([x[k] for x in rs])) for k in ("exercises", "in_stress", "in_calm")}
    print(f"  {'random allowed (mean of %d)' % args.seeds:44s} exercises {np.mean([x['exercises'] for x in rs]):.1f}  "
          f"stress {np.mean([x['in_stress'] for x in rs]):.1f}  calm {np.mean([x['in_calm'] for x in rs]):.1f}")
    path = ROOT / "results" / f"shadow_{Path(args.log).stem}.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print("saved", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
