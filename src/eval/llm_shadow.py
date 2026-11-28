"""Shadow mode with a language model as the policy, on real live-session logs (evaluation tooling, not the PPO).

Replays a session's logged one-minute readings through the same decision engine (src/live/live_engine.py) and asks
Claude, with exactly the prompt used in src/eval/llm_policy_eval.py, to choose at every decision where an exercise is
allowed. Nothing is delivered and no effect is scored (effects of untaken actions on a real person are unknown);
this compares behavior only: how often and when it would act, next to the deployed PPO's logged decisions.
Every prompt and reply is logged. Sweat was not recorded in these sessions, so it is shown as 0 (at baseline),
as the deployed agent saw it.

Usage (project root):  ANTHROPIC_API_KEY=... .venv/bin/python -I src/eval/llm_shadow.py logs/session_<stamp>_live.jsonl [...]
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
from llm_policy_eval import MODEL, SYSTEM, describe


def llm_policy(client, effort, log, eng_ref):
    def pol(obs, mask):
        if not mask[1:].any():
            return 0
        allowed = [le.ACTIONS[a] for a in np.flatnonzero(mask)]
        user = describe(obs, eng_ref[0].minute, allowed)
        resp = client.beta.messages.create(
            model=MODEL, max_tokens=16000, system=SYSTEM,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": {
                "type": "object", "properties": {"action": {"type": "string", "enum": allowed}, "reason": {"type": "string"}},
                "required": ["action", "reason"], "additionalProperties": False}}},
            messages=[{"role": "user", "content": user}])
        if resp.stop_reason == "refusal":
            choice, reason = "do_nothing", "REFUSED"
        else:
            out = json.loads(next(b.text for b in resp.content if b.type == "text"))
            choice, reason = out["action"], out["reason"]
        log.append({"minute": eng_ref[0].minute, "prompt": user, "action": choice, "reason": reason,
                    "stop_reason": resp.stop_reason, "model": resp.model,
                    "input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens})
        return le.ACTIONS.index(choice)
    return pol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    args = ap.parse_args()
    import anthropic
    client = anthropic.Anthropic()
    out = {"model": MODEL, "effort": args.effort, "system": SYSTEM, "sessions": {}}
    for path in args.logs:
        ev = [json.loads(l) for l in open(path)]
        meta = next(e for e in ev if e["event"] == "meta")
        windows = [e["values"] for e in ev if e["event"] == "window"]
        logged = [(e["minute"], e["action"]) for e in ev if e["event"] == "decision" and e.get("started")]
        log, ref = [], [None]
        eng = le.Engine(llm_policy(client, args.effort, log, ref))
        ref[0] = eng
        recs = []
        for w in windows:
            eng.add_window(w)
            while eng.can_decide() and eng.minute <= len(windows) - le.STEP_MIN:
                recs.append(eng.decide())
        started = [(r["minute"], r["action"]) for r in recs if r["started"]]
        blocks = {m: le.block_at(meta["pattern"], m) for m, _ in started}
        out["sessions"][Path(path).name] = {"pattern": meta["pattern"], "minutes": len(windows),
                                            "llm_started": started, "llm_blocks": blocks, "ppo_logged_started": logged,
                                            "calls": log}
        print(f"{Path(path).name} (pattern {meta['pattern']}): LLM started {len(started)} {started}; "
              f"deployed PPO started {len(logged)} {logged}")
    dest = ROOT / "results" / "llm_shadow.json"
    dest.write_text(json.dumps(out, indent=2, default=str))
    print("saved", dest.relative_to(ROOT))


if __name__ == "__main__":
    main()
