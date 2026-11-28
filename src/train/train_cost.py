"""Run Lakshita's wesad_ppo.py unchanged, with the environment swapped for costs.CostEnv (per-exercise costs, 2026-11-27).

wesad_ppo.py is frozen (frozen_files.json), so it is not edited: this launcher replaces env.WesadStressEnv with CostEnv
before the script imports it, then runs the script as __main__ with the same command-line flags.
Swap written by Claude at Lakshita's request (2026-11-27); the PPO code itself is hers and unchanged.

Usage (project root), the deployed model's frozen settings:
  python3.10 src/train/train_cost.py --subjects S4,S5,S6,S7,S9,S13,S14,S15,S16 --features chest_hr,chest_hrv_rmssd,wrist_eda_level,wrist_eda_trend \
      --total-timesteps 100000 --seed 42 --ent-coef 0.1 --checkpoint-every 0
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = sorted(str(d) for d in (ROOT / "src").iterdir() if d.is_dir() and not d.name.startswith("_"))
import costs
import env

env.WesadStressEnv = costs.CostEnv
print("train_cost: environment = costs.CostEnv, costs", costs.PILOT_COSTS, flush=True)
sys.argv = [str(ROOT / "wesad_ppo.py")] + sys.argv[1:]
runpy.run_path(str(ROOT / "wesad_ppo.py"), run_name="__main__")
