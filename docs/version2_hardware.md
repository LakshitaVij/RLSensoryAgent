# Version 2: testing it on myself

A chest ECG on an Arduino feeding the trained agent live, the environment bugs that this exposed, and the fixes. One person, behavior only; my body data stays private. The full story with figures and build clips is on my website: https://lakshitavij.github.io/work/rl-sensory-agent/. Back to the [main README](../README.md).

## The reward hack (simulation results, nine development people)

I tested the environment itself, not just the agent ([`src/eval/stress_test_env.py`](../src/eval/stress_test_env.py), [`src/eval/explain_oracle.py`](../src/eval/explain_oracle.py)):

- **Acting is never penalized.** Of 2,040 possible (decision, action) pairs, none lowered the reward and 19% had no effect. The hourly cap is the only brake.
- **A blind schedule nearly matches PPO.** "Always paced breathing whenever allowed", which ignores the sensors, scored 0.589 against 0.656 for the 4-reading PPO (95% bootstrap interval for the gap: -0.17 to +0.05). PPO acts at the maximum rate the lockout and cap allow. It learned which exercise and when, not whether.
- **The verifier stays sound.** Across all 22 policies tested, no score exceeded the dynamic-programming best.
- **The best plan depends on the future.** Decision trees trained to copy it from current readings scored only 0.12 to 0.48, which explains the remaining gap between PPO and the best.
- **A language model takes the same loophole.** Claude Opus 5.5, given the same four readings and a plain description of the goal, scored 0.616 (one run) and also acted at almost every chance ([`src/eval/llm_policy_eval.py`](../src/eval/llm_policy_eval.py)). So the over-acting comes from the environment's incentives, not from PPO.

## Hardware

A chest ECG (AD8232, three pads) and a finger sweat sensor (Grove GSR) on an Arduino Nano ESP32, streaming 250 samples per second over USB to a local app ([`firmware/05_ecg_gsr_stream`](../firmware/05_ecg_gsr_stream), [`src/live/live_app.py`](../src/live/live_app.py), [`app/`](../app/)). Each minute the app detects heartbeats (Pan-Tompkins through NeuroKit2), computes heart rate, HRV and sweat, and every 2 minutes after a 20-minute baseline it feeds the frozen 4-reading agent ([`src/live/live_engine.py`](../src/live/live_engine.py)). The chosen exercise plays as audio. Lost samples and invalid minutes are logged and never filled in.

- **Heart-rate check:** within 5 bpm of both an Apple Watch and a manual pulse count in 4 of 4 seated rests (pass rule set beforehand).
- **Not validated:** HRV (no reference device) and sweat (failed its check, then the connector broke). Later sessions ran on heart signals only.

## The test on me (behavior only, one person)

Before running it, I wrote down a prediction from the simulator analysis: the agent will start an exercise at the first allowed moment, whether or not I'm stressed. I ran three one-hour live sessions.

- **In every session the agent acted at the first moment its lockout allowed,** in stress and calm blocks alike.
- **Calm control (no stress task):** it started 4 exercises, so it failed the pre-set bar of at most 1, as predicted. Its probability of acting at each allowed moment was 0.85 to 0.97.
- **Shadow mode** ([`src/eval/shadow_eval.py`](../src/eval/shadow_eval.py)) re-runs the agent on the logged readings and reproduced every live decision exactly. A "free choice" mode samples from the agent's own probabilities with a logged seed ([`src/live/policy_choice.py`](../src/live/policy_choice.py)): it changed which exercise, not whether it acted.
- **Claude in shadow mode** ([`src/eval/llm_shadow.py`](../src/eval/llm_shadow.py)) would have started 3, 0 and 4 exercises in the three sessions, where PPO started 4, 4 and 4.
- **The live tests caught two protocol flaws.** The 10-minute lockout lined up with the 10-minute stress blocks, so exercises started before any stressed reading existed; later patterns offset the blocks. And the stress task (counting backwards by 17s) did not raise my heart rate, so these sessions cannot show whether the agent responds to stress.

My session logs and the full lab notebook contain my own body data and stay private. Only behavior (when the agent acted) is reported here.

## The fixes (exploratory, 2026-11-27)

I tried each exercise on myself once after a short stress task (paced breathing and the sigh calmed me most, calming audio a little, meditation and chanting barely at all, and muscle relaxation went the wrong way), and used that to fix the environment, checking every step with a replay of my calm session before wiring myself up again:

- **Fix 1: make acting cost something** ([`src/sim/costs.py`](../src/sim/costs.py)): the less an exercise did for me, the more it costs to start, and even the best one isn't free. The replay still showed four exercises; the cost changed which one it picked, not whether it acted.
- **Fix 2: a dead zone** ([`src/sim/calm_fix.py`](../src/sim/calm_fix.py)): my reward counted ordinary, everyday wobble in a resting heart as "distance from baseline", so an exercise always looked useful. Now only the part beyond two of a person's normal spreads counts: `distance = max(|z| − 2, 0)`.
- **Fix 3: let it actually learn:** looking inside the network showed it gave almost the same answer whether I was calm or stressed. It wasn't reading the sensors. With longer training (500,000 steps), less forced exploration (entropy 0.01) and the costs resized to the new reward (× 0.6), it stays quiet on my calm session and becomes likely to act when my heart rate is clearly up.

Leave-one-person-out, it beats always-act by 0.16 (bar 0.03; 0.14 vs −0.02 of the best plan) and acts about 1.6 times an hour instead of almost 5, but reaches only about 14% of the best plan, because it reacts rather than anticipates. These settings were chosen after looking and use one seed, so they are exploratory. Details: [`simulator_spec.md`](simulator_spec.md), "A cost per exercise".

## In progress and next

1. **Test it on real stress:** a live session with a stress task that actually raises my heart rate, since counting backwards never did.
2. **Randomized trials on myself** ([`src/live/minitrial.py`](../src/live/minitrial.py)): paced breathing vs physiological sigh vs sitting quietly after a mild stress task, block-randomized, with the analysis fixed in advance. These are the only part that can show whether an exercise lowers my heart rate. They're in progress, and results stay hidden until all trials are done.
3. A short-term forecast in the agent's input, an HRV reference device, and a new sweat sensor.

This is not a medical device and not medical advice. The ECG board is only used with the laptop on battery, never on mains power with electrodes on the body.
