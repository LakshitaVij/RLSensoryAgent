"""Like src/train_cost.py, but with calm_fix.CalmFixEnv (dead zone from env var DEAD_ZONE, default 2; calm starts). Exploratory, 2026-11-27."""
import runpy, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import calm_fix, env
env.WesadStressEnv = calm_fix.CalmFixEnv
print("train_calm_fix: CalmFixEnv, dead zone", calm_fix.DEAD, flush=True)
sys.argv = [str(ROOT / "wesad_ppo.py")] + sys.argv[1:]
runpy.run_path(str(ROOT / "wesad_ppo.py"), run_name="__main__")
