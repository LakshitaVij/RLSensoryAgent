"""Environment stress test and evaluation harness (evaluation tooling, not the PPO).

Scores every policy on the nine development people with the same simulator and the same best-possible
score (dynamic programming) as src/eval/oracle.py, and checks properties of the environment itself:
  - verifier soundness: no policy may score above the dynamic-programming best;
  - reward sign: whether any action can ever lower the reward (if not, acting is never penalized);
  - exploit policies: fixed "always do X" strategies and simple threshold rules on the 4 hardware readings.
PPO numbers are read from the stored leave-one-subject-out runs (reproduce with the loso.py command in
results/summary.md); everything else is recomputed here. Held-out people are never touched.

Usage (project root):  .venv/bin/python -I src/eval/stress_test_env.py [--boot 10000]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = sorted(str(d) for d in (ROOT / "src").iterdir() if d.is_dir() and not d.name.startswith("_"))
import effects as fx
import oracle
from env import WesadStressEnv, usable_subjects

HW = ["chest_hr", "chest_hrv_rmssd", "wrist_eda_level", "wrist_eda_trend"]       # the deployed agent's readings
PPO_RUNS = {"PPO, 4 hardware readings (3 seeds)": "results/loso_1793028008.json",
            "PPO, 16 readings (3 seeds)": "results/loso_1792956213.json"}
THRESHOLDS = (0.5, 1.0, 2.0)          # in baseline spreads; 1.0 is the a-priori choice, the others are reported as sensitivity
RULE_ACTION = fx.ACTIONS.index("paced_breathing")


def run(env, policy, sid, V, i_offset=0):
    """One episode; returns total reward and number of actions started (same loop as oracle.evaluate, with V cached)."""
    obs, info = env.reset(options={"subject": sid})
    total, started, i = 0.0, 0, 0
    while True:
        mask = info["action_mask"]
        a = int(policy(obs, mask, i, V)) if policy is not None else oracle.greedy_action(V, i, mask)
        obs, r, term, trunc, info = env.step(a)
        total, started, i = total + r, started + int(a != 0), i + 1
        if term or trunc:
            return total, started, i


def always(a):
    return lambda obs, mask, i, V: a if mask[a] else 0


def threshold(kind, t):
    def pol(obs, mask, i, V):
        hr, hrv, eda = obs[0], obs[1], obs[2]
        hit = {"heart rate high": hr > t, "HRV low": hrv < -t, "sweat high": eda > t,
               "any of the three": hr > t or hrv < -t or eda > t}[kind]
        return RULE_ACTION if hit and mask[RULE_ACTION] else 0
    return pol


def boot_ci(x, n, rng):
    x = np.asarray(x, float)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--random-seeds", type=int, default=20)
    args = ap.parse_args()
    t0 = time.time()
    subs = sum(usable_subjects().values(), [])
    env4 = WesadStressEnv(subjects=subs, features=HW)
    env16 = WesadStressEnv(subjects=subs)

    V, best, steps = {}, {}, {}
    for s in subs:
        V[s] = oracle.action_values(env16, s)
        best[s], _ = oracle.optimal_plan(V[s], env16.cap_n)
        steps[s] = V[s].shape[0]

    # reward sign: can any action, started at any decision, make the total reward lower than doing nothing?
    allv = np.concatenate([V[s][:, 1:].ravel() for s in subs])
    reward_sign = {"min_action_value": float(allv.min()), "share_negative": float((allv < -1e-12).mean()),
                   "share_zero": float((np.abs(allv) <= 1e-12).mean()), "n_values": int(allv.size)}

    pols = {"do nothing": (env4, always(0)), "hindsight greedy (sees the future)": (env4, None),
            "fair rule (persistence, 16 readings)": (env16, None)}
    for a in range(1, len(fx.ACTIONS)):
        pols[f"always {fx.ACTIONS[a].replace('_', ' ')} when allowed"] = (env4, always(a))
    for kind in ("heart rate high", "HRV low", "sweat high", "any of the three"):
        for t in THRESHOLDS:
            pols[f"rule: breathing if {kind} (> {t:g} spread)"] = (env4, threshold(kind, t))

    rows = {}
    for name, (env, pol) in pols.items():
        if name.startswith("fair rule"):
            fair = oracle.persistence_policy(env16)
            pol = lambda obs, mask, i, V, f=fair: f(obs, mask)
        per = {}
        for s in subs:
            tot, n, k = run(env, pol, s, V[s])
            per[s] = {"total": tot, "frac": tot / best[s], "starts": n, "hours": k * 2 / 60}
        rows[name] = per
    rng = np.random.default_rng(0)
    per = {s: {"total": 0.0, "frac": 0.0, "starts": 0.0, "hours": 0.0} for s in subs}
    for seed in range(args.random_seeds):
        r = np.random.default_rng(seed)
        pol = lambda obs, mask, i, V, r=r: int(r.choice(np.flatnonzero(mask)))
        for s in subs:
            tot, n, k = run(env4, pol, s, V[s])
            per[s]["total"] += tot / args.random_seeds
            per[s]["frac"] += tot / best[s] / args.random_seeds
            per[s]["starts"] += n / args.random_seeds
            per[s]["hours"] = k * 2 / 60
    rows[f"random allowed action (mean of {args.random_seeds} seeds)"] = per

    for name, path in PPO_RUNS.items():
        d = json.loads((ROOT / path).read_text())
        per = {}
        for s in subs:
            fs = [r["model"] / r["best"] for r in d["rows"] if r["held_out"] == s]
            st = [sum(v for k, v in r["mix"].items() if k != "do_nothing") for r in d["rows"] if r["held_out"] == s]
            per[s] = {"total": float("nan"), "frac": float(np.mean(fs)), "starts": float(np.mean(st)), "hours": steps[s] * 2 / 60}
        rows[name] = per

    # verifier soundness: no recomputed policy may beat the dynamic-programming best
    worst = max(v["total"] - best[s] for name, per in rows.items() if not name.startswith("PPO") for s, v in per.items())
    sound = bool(worst <= 1e-9)

    ref = rows["PPO, 4 hardware readings (3 seeds)"]
    table = []
    for name, per in rows.items():
        f = [per[s]["frac"] for s in subs]
        diff = [per[s]["frac"] - ref[s]["frac"] for s in subs]
        rate = np.mean([per[s]["starts"] / per[s]["hours"] for s in subs])
        lo, hi = boot_ci(f, args.boot, rng)
        dlo, dhi = boot_ci(diff, args.boot, rng)
        table.append({"policy": name, "score": float(np.mean(f)), "ci95": [lo, hi], "minus_ppo4": float(np.mean(diff)),
                      "minus_ppo4_ci95": [dlo, dhi], "actions_per_hour": float(rate),
                      "per_subject": {s: round(per[s]["frac"], 4) for s in subs}})
    table.sort(key=lambda r: -r["score"])

    print(f"Development people: {', '.join(subs)} (held-out people not used). {time.time() - t0:.0f} s")
    print(f"Verifier soundness (no policy above the best possible): {'PASS' if sound else 'FAIL'} (largest excess {worst:.2e})")
    print(f"Reward sign over {reward_sign['n_values']} (decision, action) values: min {reward_sign['min_action_value']:.4f}, "
          f"negative {100 * reward_sign['share_negative']:.1f}%, exactly zero {100 * reward_sign['share_zero']:.1f}%")
    print(f"\n{'policy':52s}{'score':>7s}{'95% CI':>15s}{'vs PPO-4':>10s}{'95% CI':>17s}{'acts/h':>8s}")
    for r in table:
        print(f"{r['policy'][:52]:52s}{r['score']:7.3f}  [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]{r['minus_ppo4']:+10.3f}"
              f"  [{r['minus_ppo4_ci95'][0]:+.2f}, {r['minus_ppo4_ci95'][1]:+.2f}]{r['actions_per_hour']:8.2f}")
    out = ROOT / "results" / f"env_stress_test_{int(time.time())}.json"
    out.write_text(json.dumps({"subjects": subs, "verifier_sound": sound, "largest_excess": float(worst), "reward_sign": reward_sign,
                               "ppo_sources": PPO_RUNS, "thresholds": THRESHOLDS, "rule_action": fx.ACTIONS[RULE_ACTION],
                               "bootstrap": args.boot, "table": table}, indent=2))
    print("saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
