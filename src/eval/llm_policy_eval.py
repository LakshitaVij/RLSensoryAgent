"""A language model as the policy, scored with the same simulator and verifier (evaluation tooling, not the PPO).

At every decision where an exercise is allowed, the model gets exactly what the deployed 4-reading agent sees
(the four readings in baseline spreads, lockout and hourly-cap state, the allowed actions) plus a plain
description of the goal and limits, and returns one action as JSON. When no exercise is allowed the action is
"do nothing" without a call. Scored as a fraction of the dynamic-programming best on the nine development
people. Every prompt and reply is logged. Held-out people are never touched.

Needs the anthropic package in .venv and credentials (ANTHROPIC_API_KEY or an `ant auth login` profile).
Usage (project root):  .venv/bin/python -I src/eval/llm_policy_eval.py --dry-run      # prints one prompt, no calls
                       .venv/bin/python -I src/eval/llm_policy_eval.py [--subjects S5,S6] [--effort medium]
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
from stress_test_env import HW, run

MODEL = "claude-opus-5-5"
SYSTEM = """You choose stress-regulation exercises for one person wearing sensors, every 2 minutes.
Goal: bring the person's body back toward their own calm baseline (measured in their first 20 minutes). The score
weights heart-rate variability most, then heart rate, sweat and breathing.
Readings are given in units of the person's baseline spread: 0 = at baseline; heart rate +2 = two spreads above
baseline (more aroused); HRV -2 = two spreads below baseline (more aroused); sweat level +2 = more aroused;
sweat trend = recent change in sweat. Values are capped at +/-5; a missing reading is shown as 0.
Each exercise lasts 5 minutes and its effect fades over the next 5; no new exercise can start for 10 minutes
after one starts, and at most 4 can start in any 60 minutes. "do_nothing" is always allowed.
Pick exactly one of the allowed actions."""


def describe(obs, minute, allowed):
    r = dict(zip(HW, obs[:4]))
    return (f"Minute {minute} of the session.\n"
            f"Heart rate {r['chest_hr']:+.2f}, HRV {r['chest_hrv_rmssd']:+.2f}, sweat level {r['wrist_eda_level']:+.2f}, "
            f"sweat trend {r['wrist_eda_trend']:+.2f} (baseline spreads).\n"
            f"Exercises started in the last 60 minutes: {round(obs[5] * 4)} of 4.\n"
            f"Allowed actions: {', '.join(allowed)}.")


def make_policy(client, env, effort, log):
    def pol(obs, mask, i, V):
        if not mask[1:].any():
            return 0
        allowed = [fx.ACTIONS[a] for a in np.flatnonzero(mask)]
        user = describe(obs, env.minute, allowed)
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
        log.append({"subject": env.sid, "minute": env.minute, "prompt": user, "action": choice, "reason": reason,
                    "stop_reason": resp.stop_reason, "model": resp.model,
                    "input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens})
        return fx.ACTIONS.index(choice)
    return pol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    subs = args.subjects.split(",") if args.subjects else sum(usable_subjects().values(), [])
    env = WesadStressEnv(subjects=subs, features=HW)
    if args.dry_run:
        obs, info = env.reset(options={"subject": subs[0]})
        print("SYSTEM:\n" + SYSTEM + "\n\nUSER:\n" + describe(obs, env.minute, [fx.ACTIONS[a] for a in np.flatnonzero(info["action_mask"])]))
        return
    import anthropic
    client = anthropic.Anthropic()
    log, rows, t0 = [], {}, time.time()
    for s in subs:
        V = oracle.action_values(env, s)
        best, _ = oracle.optimal_plan(V, env.cap_n)
        tot, n, k = run(env, make_policy(client, env, args.effort, log), s, V)
        rows[s] = {"frac": tot / best, "starts": n, "hours": k * 2 / 60}
        print(f"{s:4s} score {tot / best:.3f}  exercises {n}", flush=True)
    score = float(np.mean([r["frac"] for r in rows.values()]))
    tok_in, tok_out = sum(x["input_tokens"] for x in log), sum(x["output_tokens"] for x in log)
    print(f"\n{MODEL} (effort {args.effort}) as the policy: score {score:.3f} on {len(subs)} people; {len(log)} calls; "
          f"{tok_in} input / {tok_out} output tokens; refusals {sum(x['stop_reason'] == 'refusal' for x in log)}; {time.time() - t0:.0f} s")
    path = ROOT / "results" / f"llm_policy_{int(time.time())}.json"
    path.write_text(json.dumps({"model": MODEL, "effort": args.effort, "system": SYSTEM, "subjects": subs, "score": score,
                                "per_subject": rows, "calls": log}, indent=2))
    print("saved", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
