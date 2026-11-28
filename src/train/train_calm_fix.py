"""Like src/train/train_cost.py, but with calm_fix.CalmFixEnv (dead zone from env var DEAD_ZONE, default 2; calm starts). Exploratory, 2026-11-27."""
import runpy, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = sorted(str(d) for d in (ROOT / "src").iterdir() if d.is_dir() and not d.name.startswith("_"))
import calm_fix, env
env.WesadStressEnv = calm_fix.CalmFixEnv
print("train_calm_fix: CalmFixEnv, dead zone", calm_fix.DEAD, flush=True)
sys.argv = [str(ROOT / "wesad_ppo.py")] + sys.argv[1:]
runpy.run_path(str(ROOT / "wesad_ppo.py"), run_name="__main__")
