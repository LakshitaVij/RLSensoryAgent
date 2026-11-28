"""Rule 2 for the exploratory calm fix (2026-11-27): leave-one-person-out on the nine development people.

For each person: train Lakshita's unchanged wesad_ppo.py (via src/train/train_calm_fix.py: dead zone 2, costs, calm starts) on the other
eight, 500,000 steps, entropy 0.01, seed 42, the 4 deployed readings; then score the held-out-in-fold person from minute 20 in
CalmFixEnv (dead zone 2, costs, no calm start) as a fraction of the best possible plan (DP verifier with dead-zone values and costs).
Compared with "always breathing when allowed" and "do nothing" under the same rewards. Pass (spec): PPO beats always-act by > 0.03.
Usage (project root):  python3.10 src/eval/loso_calm_fix.py
"""
import json, os, re, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = sorted(str(d) for d in (ROOT / "src").iterdir() if d.is_dir() and not d.name.startswith("_"))
sys.path.insert(0, str(ROOT))
import calm_fix, oracle, policy_choice as pc
import effects as fx
from env import START_MIN, STEP_MIN, usable_subjects

F = ["chest_hr", "chest_hrv_rmssd", "wrist_eda_level", "wrist_eda_trend"]
NINE = sum(usable_subjects().values(), [])
B = fx.ACTIONS.index("paced_breathing")


def values(env, sid):
    """V[i, a] under the dead-zone reward minus the cost (same arithmetic as CalmFixEnv.step)."""
    env.reset(options={"subject": sid})
    d, K = env.data[sid], oracle.n_steps(env, sid)
    last_w = START_MIN + STEP_MIN * K - 1
    V = np.zeros((K, len(fx.ACTIONS)))
    for i in range(K):
        s = START_MIN + STEP_MIN * i
        for a in range(1, len(fx.ACTIONS)):
            env.active, tot = (fx.ACTIONS[a], s), 0.0
            for m in range(fx.LOCKOUT_MIN):
                w = s + m
                if w > last_w:
                    break
                zr, zs = env._z(d["raw"][w]), env._z(env._sim_row(w))
                for sig, wt in env.weights.items():
                    j = env.idx[fx.REWARD_FEATURE[sig]]
                    if np.isfinite(zr[j]) and np.isfinite(zs[j]):
                        tot += wt * (max(abs(zr[j]) - env.dead, 0) - max(abs(zs[j]) - env.dead, 0)) / STEP_MIN
            V[i, a] = tot - env.cost_vec[a]
    env.active = None
    return V


def run(env, sid, pol):
    o, info = env.reset(options={"subject": sid})
    R = n = steps = 0
    while True:
        o, r, t, tr, info = env.step(pol(o, info["action_mask"]))
        R += r; n += info["started"]; steps += 1
        if t or tr:
            return R, n / (steps * STEP_MIN / 60)


def main():
    out = {"setup": __doc__.strip().splitlines()[0], "people": {}}
    for sid in NINE:
        train = [s for s in NINE if s != sid]
        cmd = [sys.executable, str(ROOT / "src" / "train" / "train_calm_fix.py"), "--subjects", ",".join(train), "--features", ",".join(F),
               "--total-timesteps", "500000", "--seed", "42", "--ent-coef", "0.01", "--checkpoint-every", "0"]
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, "DEAD_ZONE": "2"})
        m = re.search(r"saved model to (\S+\.pt)", res.stdout)
        if not m:
            sys.exit(res.stderr[-1500:])
        env = calm_fix.CalmFixEnv(subjects=[sid], features=F, dead=2.0, calm_start=False)
        best = oracle.optimal_plan(values(env, sid))[0]
        row = {"best": best}
        for name, pol in {"ppo": pc.make_policy(ROOT / m.group(1), F, "top", None), "always_breathing": lambda o, k: B if k[B] else 0,
                          "do_nothing": lambda o, k: 0}.items():
            R, rate = run(env, sid, pol)
            row[name] = {"reward": R, "fraction_of_best": R / best if best > 0 else None, "per_hour": rate}
        out["people"][sid] = row
        print(sid, {k: (round(v["fraction_of_best"], 3) if isinstance(v, dict) and v["fraction_of_best"] is not None else v) for k, v in row.items()},
              "ppo/hour", round(row["ppo"]["per_hour"], 2), flush=True)
    f = lambda k: [r[k]["fraction_of_best"] for r in out["people"].values() if r[k]["fraction_of_best"] is not None]
    gap = np.array(f("ppo")) - np.array(f("always_breathing"))
    out["mean"] = {k: float(np.mean(f(k))) for k in ("ppo", "always_breathing", "do_nothing")}
    out["mean_per_hour"] = {k: float(np.mean([r[k]["per_hour"] for r in out["people"].values()])) for k in ("ppo", "always_breathing")}
    out["ppo_minus_always"] = float(gap.mean())
    out["rule2_pass"] = bool(gap.mean() > 0.03)
    print("MEAN", out["mean"], "per hour", out["mean_per_hour"], "PPO - always", round(gap.mean(), 3), "rule 2 pass:", out["rule2_pass"])
    p = ROOT / "results" / f"loso_calm_fix_{int(time.time())}.json"
    p.write_text(json.dumps(out, indent=1))
    print("saved", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
