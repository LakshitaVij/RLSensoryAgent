"""SECOND USE OF THE HELD-OUT PEOPLE (Version 1 follow-up, approved by Lakshita 2026-11-07).

Scores ONE already-trained model, the deployed 4-reading agent (models/final_4reading_seed42.pt), on the five
held-out people, greedily, with the same scoring code and yardsticks as src/eval/final_eval.py. Nothing is trained or tuned.
The first held-out run (results/final_eval_*.json) only covered the 16-reading and watch-only models.

Run:  python3.10 src/eval/final_eval_hardware.py --confirm OPEN-HELD-OUT-SECOND-USE
It refuses a second run of itself. Result: a simulation result, labeled as the second use of the held-out set.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = sorted(str(d) for d in (ROOT / "src").iterdir() if d.is_dir() and not d.name.startswith("_"))
CONFIRM = "OPEN-HELD-OUT-SECOND-USE"
MODEL = ROOT / "models" / "final_4reading_seed42.pt"
FEATURES = ["chest_hr", "chest_hrv_rmssd", "wrist_eda_level", "wrist_eda_trend"]
SHA_PREFIX = "a561a993a6c492e0"          # recorded in docs/simulator_spec.md on 2026-10-28


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", default="")
    args = ap.parse_args()
    if args.confirm != CONFIRM:
        sys.exit(f"refusing: this opens the 5 held-out people a second time. Re-run with --confirm {CONFIRM}.")
    if list((ROOT / "results").glob("heldout_hardware_*.json")):
        sys.exit("refusing: this script has already been run. Not rerunning to improve a score.")
    sha = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if not sha.startswith(SHA_PREFIX):
        sys.exit(f"refusing: the model file is not the one recorded on 2026-10-28 (sha256 {sha[:16]}...).")

    import oracle
    from env import WesadStressEnv
    from eval_policy import load_policy
    held = json.loads((ROOT / "splits.json").read_text())["held_out"]
    heldout_dir = ROOT / "data" / "heldout" / "features"
    env16 = WesadStressEnv(subjects=held, features_dir=heldout_dir, held_out_ok=True)            # the reward/yardsticks use all signals
    env4 = WesadStressEnv(subjects=held, features_dir=heldout_dir, held_out_ok=True, features=FEATURES)
    policy = load_policy(str(MODEL), features=FEATURES)
    rng = np.random.default_rng(0)
    rand = lambda obs, m: int(rng.choice(np.flatnonzero(m)))

    rows = []
    for sid in held:
        mo = oracle.evaluate(env4, policy, [sid], "model")[0]
        hs = oracle.evaluate(env16, None, [sid], "hindsight")[0]
        rd = oracle.evaluate(env16, rand, [sid], "random")[0]
        rows.append({"subject": sid, "best": mo["best"], "model": mo["total"], "hindsight": hs["total"], "random": rd["total"],
                     "match_rate": mo["match_rate"], "mix": mo["mix"]})
    frac = lambda k: np.array([r[k] / r["best"] for r in rows])
    print("HELD-OUT, SECOND USE: deployed 4-reading agent (fraction of the best possible score)")
    print(f"  model {frac('model').mean():.2f}   hindsight {frac('hindsight').mean():.2f}   random {frac('random').mean():.2f}")
    for r in rows:
        print(f"  {r['subject']}: model {r['model'] / r['best']:.2f}  total reward {r['model']:.3f}  mix {r['mix']}")
    path = ROOT / "results" / f"heldout_hardware_{int(time.time())}.json"
    path.write_text(json.dumps({"note": "second use of the held-out set; one model, one seed, nothing tuned", "model": MODEL.name,
                                "model_sha256": sha, "features": FEATURES, "rows": rows}, indent=2))
    print("saved", path, "(a simulation result; do not rerun to improve it)")


if __name__ == "__main__":
    main()
