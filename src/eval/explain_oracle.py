"""How simple is the best-possible policy? (evaluation tooling, not the PPO)

Follows the dynamic-programming best plan on each development person, records the agent's observation at
every decision where an action was allowed, and labels it with the plan's choice. Small decision trees
(depth 1 to 3) are fit to imitate that choice, scored leave-one-subject-out as policies in the simulator
(fraction of the best possible, same scorer as src/eval/oracle.py), and compared with PPO and the fair rule.
If a depth-2 tree matches PPO, the best policy in this simulator is close to a threshold rule.

Usage (project root):  .venv/bin/python -I src/eval/explain_oracle.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = sorted(str(d) for d in (ROOT / "src").iterdir() if d.is_dir() and not d.name.startswith("_"))
import effects as fx
import oracle
from env import WesadStressEnv, usable_subjects

READINGS = {"4 hardware readings": ["chest_hr", "chest_hrv_rmssd", "wrist_eda_level", "wrist_eda_trend"], "16 readings": None}
BOOK = ["lockout_left", "actions_this_hour", "cap_reached"]


def plan_states(env, sid, V):
    _, plan = oracle.optimal_plan(V, env.cap_n)
    obs, info = env.reset(options={"subject": sid})
    X, y, i = [], [], 0
    while True:
        mask = info["action_mask"]
        a = plan.get(i, 0)
        if mask[1:].any():
            X.append(obs.copy())
            y.append(a)
        obs, _, term, trunc, info = env.step(a)
        i += 1
        if term or trunc:
            return np.array(X), np.array(y)


def score(env, clf, sid, V, best):
    obs, info = env.reset(options={"subject": sid})
    total = 0.0
    while True:
        mask = info["action_mask"]
        a = int(clf.predict(obs[None])[0]) if mask[1:].any() else 0
        a = a if mask[a] else 0
        obs, r, term, trunc, info = env.step(a)
        total += r
        if term or trunc:
            return total / best


def main():
    t0 = time.time()
    subs = sum(usable_subjects().values(), [])
    out = {"subjects": subs, "results": {}}
    for label, feats in READINGS.items():
        env = WesadStressEnv(subjects=subs, features=feats)
        names = (feats or env.names) + BOOK
        V = {s: oracle.action_values(env, s) for s in subs}
        best = {s: oracle.optimal_plan(V[s], env.cap_n)[0] for s in subs}
        data = {s: plan_states(env, s, V[s]) for s in subs}
        allX = np.vstack([data[s][0] for s in subs])
        ally = np.concatenate([data[s][1] for s in subs])
        mix = {fx.ACTIONS[a]: int((ally == a).sum()) for a in np.unique(ally)}
        print(f"\n== {label}: {len(ally)} decisions where an action was allowed; best plan's choices: {mix}")
        res = {"best_plan_choices": mix}
        for depth in (1, 2, 3):
            fr, acc = [], []
            for s in subs:
                tr = [t for t in subs if t != s]
                clf = DecisionTreeClassifier(max_depth=depth, random_state=0)
                clf.fit(np.vstack([data[t][0] for t in tr]), np.concatenate([data[t][1] for t in tr]))
                fr.append(score(env, clf, s, V[s], best[s]))
                acc.append(float((clf.predict(data[s][0]) == data[s][1]).mean()))
            full = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(allX, ally)
            rules = export_text(full, feature_names=names, class_names=[fx.ACTIONS[c] for c in full.classes_], decimals=2)
            res[f"depth_{depth}"] = {"score_loso": float(np.mean(fr)), "per_subject": dict(zip(subs, map(float, fr))),
                                     "imitation_accuracy_loso": float(np.mean(acc)), "rules_all_people": rules}
            print(f"depth {depth}: score {np.mean(fr):.3f} (leave-one-person-out), imitates best plan {100 * np.mean(acc):.0f}% of decisions")
            if depth == 2:
                print(rules)
        out["results"][label] = res
    path = ROOT / "results" / f"explain_oracle_{int(time.time())}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"saved {path.relative_to(ROOT)} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
