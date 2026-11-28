# RL sensory

A reinforcement-learning agent that learns which calming exercise to suggest, and when, from wearable sensor readings: trained in a simulator built on the WESAD dataset, then run live on me through an Arduino ECG.

**Full write-up, with figures and build clips:** https://lakshitavij.github.io/work/rl-sensory-agent/

## Overview

Here I have built a reinforcement learning agent that learns which stress regulation exercise to suggest and when, from wearable sensor readings.

 It is trained in a simulator built on the WESAD dataset.

Version 1 acts as a rehearsal inside a simulator. The practise world replays real WESAD recordings, and each action’s effect comes from published papers , so the agent can only learn what we have put into it. Version 1 tests whether the PPO learning machinery works , like can it find the best actions the simulator implies, measured against a computed best possible score?

The simulator alone cannot show whether the actions help real people, and that is what version 2 is for! In version 2 I tested this trained RL agent on myself: a chest ECG reads my heart, and when I drift from my own baseline, the agent plays an exercise through my earbuds, intended to bring those signals back toward baseline. Running it on me exposed bugs in my environment, which I then fixed.

I am building this system since stress is an unfortunate constant of our modern world, and makes us vulnerable to a whole array of diseases, unhealthy coping patterns, and just an overall decreased quality of life. I also wanted to teach myself hardware and build out my own RL agent project. So I thought to combine these two aspects and see if I could help build an external regulation system that actually works using hardware x RL, which just tells you to breathe when you forget to. 

## How it works

Every 2 minutes the agent looks at 16 readings from the body (heart, sweat, breathing, muscle tension, temperature, movement) and picks one of 7 actions: do nothing, paced breathing, calming audio, progressive muscle relaxation, haptic pulse, guided meditation, or physiological sigh.The simulator then nudges the person's real recorded signals toward their own baseline, using effect sizes taken from papers, and the agent is rewarded for how much closer to baseline the person gets.

We replay real recordings of people's heart, sweat and breathing, and when the agent picks an exercise, we temporarily nudge those readings toward the person's own baseline by the amount published papers report for that exercise, never changing the recording itself. The agent earns reward for how much closer to baseline the nudged readings are than the real ones, and it practices this over thousands of moments and people. So it learns when to pick which exercise, but because the effects come from papers, it can't tell us whether the exercises work on real people, which is what Version 2 on myself tests.

## Results at a glance

| | Result |
| --- | --- |
| **Version 1** (simulator, 5 held-out people) | PPO reached 0.71 of the best possible plan (random 0.28, hindsight yardstick 0.78) |
| **The reward hack** (9 development people) | Acting never lowered the reward (0 of 2,040 cases), so "always do breathing" scored 0.589 against PPO's 0.656 |
| **Version 2** (live, on me) | In a calm session with no stress task, the agent still started 4 exercises (pre-set bar: at most 1), as predicted |
| **The fixes** (exploratory) | With exercise costs, a dead zone and longer training, it starts 0 in a replay of that calm session; leave-one-person-out it beats always-act by 0.16 but reaches only about 14% of the best plan |

All numbers are simulation results except the live session, which shows behavior only. None of this shows the exercises help real people.

## Read more

- [Version 1: the simulator](docs/version1_simulator.md): pipeline, how scores work, the reward, results, where it fails, citations.
- [Version 2: testing it on myself](docs/version2_hardware.md): the reward hack, the hardware, the live test, and the fixes.
- [How to reproduce](docs/reproduce.md): environments, data, and the run commands.
- [Simulator spec](docs/simulator_spec.md): every design decision, effect size and source, in full.
- [Firmware](firmware/): the Arduino sketches and wiring.

## Repository layout

```
wesad_ppo.py          my PPO (CleanRL-style, action masking)
src/data/             WESAD loading, unit checks, features, the subject splits
src/sim/              the simulator (env.py, effects.py), variants, and the Version 2 costs and dead zone
src/eval/             the exact verifier (oracle.py), leave-one-person-out, held-out runs, shadow replays
src/train/            launchers that run wesad_ppo.py with the Version 2 environments
src/live/             the live app, decision engine, ECG processing and mini-trials
tests/                79 tests, run on the real processed WESAD files
docs/                 the detail READMEs above, the full spec, session protocol, hardware notes
firmware/             Arduino Nano ESP32 sketches
app/                  the live session page
results/summary.md    aggregate numbers for every run
```

WESAD data, trained models, session logs and audio are not in the repo. My session logs and lab notebook contain my body data and stay private. Not a medical device and not medical advice.

## License

All rights reserved.
