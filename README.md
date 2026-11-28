# RL sensory

Tag: Reinforcement learning · PyTorch · WESAD · Arduino ECG

We live in an incredibly stressful world. With uncertain job markets, global shadow wars, constant supply chain disruptions and an ever more connected global economy, it is hard to find a moment of peace for yourself, and even harder to know when and how to look for one. And as people live longer, many chronic diseases are linked to stress. It is more important than ever to find ways to manage stress and find calm in chaos.

I have been very curious about building hardware prototypes myself, and about reinforcement learning and where it can be used. Building healthcare solutions at scale is also the reason I pivoted to engineering! To marry all my curiosities, I built a healthcare reinforcement-learning environment from real wearable data, scored it with an exact verifier, found that its reward could be gamed, predicted the agent would game it in real life too, and then wired up an ECG to test that prediction on my own body.

> A caveat: this is definitely not a medical device, or proof that any exercise calms a real person. The first part is a rehearsal inside a simulator, so the agent can only learn what published effect sizes put into it. It shows the learning machinery works, and where the environment breaks. To go further, I ran mini-trials on myself to see what the effects look like on a real body. Of course, people can vary a lot:

**Mini-trials on me (pilot, one trial per exercise).** Each trial: 3 minutes of seated rest, 2 minutes of counting backwards from 2023 in steps of 17, then 5 minutes of one exercise (or sitting quietly). The number is how much my heart rate changed by the last 3 minutes of the exercise, compared with that trial's own resting minutes, rounded to the nearest 5.

| Exercise | Change in heart rate (beats per minute, rounded) |
| --- | --- |
| Paced breathing (4 s in, 6 s out) | about −15 |
| Physiological sigh | about −10 |
| Calming audio | about −5 |
| Chanting "Om" | about 0 |
| Guided meditation | about 0 |
| Progressive muscle relaxation | about +5 |
| Sitting quietly (no audio) | about +15 |

*One trial each, on one person, on one afternoon: a rough first look, not a measured effect. The paced-breathing trial started right after I sat down, so its drop is probably too big. Muscle relaxation means tensing muscles, which raises heart rate in the short run. A proper randomized study (24 trials, analysis fixed in advance) is running.*

## The environment

I used WESAD, a public dataset of 15 people wearing chest and wrist sensors through rest, stress and amusement. My simulator replays their real recordings. Every 2 minutes, an agent chooses to do nothing or start one of six calming exercises: paced breathing, a physiological sigh, calming audio, progressive muscle relaxation, guided meditation or a haptic pulse. When it starts one, the person's heart rate, heart-rate variability, sweat and breathing move back toward that person's own baseline by an effect size taken from a published study.

The reward is how far those signals move back toward baseline, weighted toward the heart signals. The weights are my design choice, so I tested how sensitive the results are to them. Each exercise lasts 5 minutes, then a 10-minute lockout applies, with at most 4 exercises an hour. The stress and rest labels never enter the agent's inputs or its reward.

Some data decisions along the way: WESAD's chest signals were already in physical units, so the readme's conversion formulas would have corrupted them. Wrist heart-rate variability was dropped because it was implausible at 64 samples per second.

## The verifier

To know whether a score is good, you need the optimal score. Here, an exercise's effect depends only on when it starts, so dynamic programming can compute the exact best plan for every recording. My verifier is an answer key that never trains the agent, only scores it. Every policy's score is a percentage of the best possible plan. None ever scored above 100%, which is a check that the verifier really finds the best.

I trained PPO, which I wrote myself in PyTorch (using CleanRL's implementation as a guide), with action masking for the lockout, on 9 development people. I compared policies with leave-one-person-out, and opened 5 held-out people exactly once for the final score: PPO reached 71% of the best possible plan, against 28% for random choices.

## The reward hack

Then I started stress-testing the environment, not just the agent. At every 2-minute decision point in the development recordings, I tried every exercise and checked what it did to the reward: 2,040 cases in total. None scored worse than doing nothing. Acting was always free, so the smart move was simply to act whenever the rules allowed.

A strategy that never even looks at the sensors scored close to PPO (59% vs 66% of the best plan), and PPO was acting as often as it possibly could. That should have told me: PPO had found a loophole in the reward I wrote, and it was exploiting it correctly. When I dropped Claude in as the policy, it took the same loophole. That's when I knew the problem was my environment, not the optimizer.

One more thing I learned: I trained decision trees to copy the perfect plan using only the current readings, and they managed just 12 to 48% of perfect. The perfect plan saves exercises for spikes that haven't happened yet, which you can only know from the future. That's a big part of the gap still left between the agent and perfect.

## The prediction, and the build

If the agent learned to act on a schedule in simulation, it should act on a schedule in real life too. I hypothesized this before testing it, then built the hardware to check it: a chest ECG (an AD8232 with three pads) on an Arduino Nano ESP32, streaming 250 samples a second over USB to a local app. Each minute the app detects heartbeats with the Pan-Tompkins method, computes heart rate and heart-rate variability, and feeds the frozen agent. The agent's chosen exercise plays as audio. Missing data is logged and never filled in.

Before trusting it, I checked heart rate against an Apple Watch and a manual pulse count: within 5 beats per minute in 4 of 4 rests. The sweat sensor failed its check and later broke, so the sessions ran on heart signals alone.

## The test on me

I ran the agent live on myself for three one-hour sessions. In every one, it started an exercise the moment the rules allowed, whether I was stressed or calm. The clearest case is the calm control, a session with no stress task at all:

```
minute  0 ─────────── 20 ──── 22 ──────── 32 ──────── 42 ──────── 52 ───── 60
        baseline (no actions) │ sigh     │ breathing │ audio     │ audio
```

*Calm control: no stress task. The agent started 4 exercises, one each time its 10-minute lockout ended. Its chance of acting at each allowed moment was 85 to 97%.*

My pass rule, set before the session, allowed at most one exercise. It failed, just as I had hypothesized. Re-running the agent on the logged readings reproduced every one of its decisions. Letting it sample from its own probabilities instead of always taking its top pick changed *which* exercise it chose, never *whether* it acted.

The live tests also caught two flaws the simulator never showed me. My 10-minute lockout lined up with my 10-minute stress blocks, so exercises started before any stressed reading existed. And my stress task, counting backwards by 17s, didn't actually raise my heart rate.

## The changes

**Fix 1: make acting cost something.** I tried each exercise on myself once, after a short stress task, and used how much each one calmed me to give it its own cost: the less it did for me, the more it costs to start, and even the optimal one isn't free. I retrained and replayed my calm session through the new agent before wiring myself up again. **It still started four exercises.** The cost changed which one it picked, now always the cheapest, but not whether it acted.

**Fix 2: give it calm to learn from.** My guess was that WESAD has almost no calm in it: after the baseline, the recordings are stress, amusement and meditation, back to back. So I let training episodes start inside each person's resting baseline. The verifier killed that idea in five minutes: even in the resting minutes, breathing still paid off every single time. That pointed at the real bug. **My reward counted ordinary, everyday wobble in a resting heart as "distance from baseline" to fix**, so an exercise always looked useful, even on someone perfectly calm. I added a dead zone: anything within two of a person's normal spreads now counts as calm. The verifier agreed: no exercise is worth it in the resting minutes anymore, while about half the moments in the stressful parts still are.

**Fix 3: let it actually learn.** The environment was fixed, and the replay still showed four exercises. So I looked inside the trained network: it gave almost the same answer whether my readings were calm or clearly stressed. **It wasn't reading the sensors.** That also explains the very first result: it acted on a schedule partly because it was ignoring them. With longer training and less forced exploration, it finally changed: on my calm session it now starts nothing, and it only becomes likely to act when my heart rate is clearly up.

These last settings were chosen after looking, so they're exploratory. Then I ran the fair test, leave-one-person-out: each WESAD person is scored by an agent that never trained on them, as a fraction of the best possible plan:

`score = agent's total reward ÷ best plan's total reward`

My pre-set rule was that the agent must beat the "always do breathing, ignore the sensors" strategy by more than seed noise:

`score(agent) − score(always act) > 0.03`

It passed, but the first version overcorrected and almost never acted. The reason was the costs. Each exercise gets a cost between a **floor** and a **ceiling**:

`cost = floor + (ceiling − floor) × (1 − my drop ÷ best drop)`

- **my drop** is how much that exercise lowered my heart rate in the mini-trials (an exercise that raised it counts as 0).
- **best drop** is the biggest drop any exercise managed (paced breathing).
- **my drop ÷ best drop** is how good the exercise was compared with the best one, from 0 (did nothing) to 1 (the best).
- **1 − that** flips it into how much *worse* than the best it was.

So the best exercise costs exactly the floor, an exercise that did nothing costs exactly the ceiling, and everything else lands in between in proportion. For example, with a floor of 0.10 and a ceiling of 0.41:

- **Paced breathing** (the best, about −15): 1 − 15 ÷ 15 = 0, so cost = **0.10**
- **Sigh** (about −10): 1 − 10 ÷ 15 ≈ 0.33, so cost ≈ 0.10 + 0.31 × 0.33 ≈ **0.20**
- **Meditation** (about 0): 1 − 0 ÷ 15 = 1, so cost = **0.41**

The floor keeps every exercise from being free, and the ceiling is the typical reward for starting an exercise in the simulator, so an exercise that did nothing for me only pays off when it's unusually helpful.

Under the new reward, a reading only counts as "off" once it leaves my normal range. First, each reading is put on my own scale:

`z = (reading − my baseline) ÷ my baseline spread`

- **my baseline** is my average over the first 20 minutes of the session.
- **my baseline spread** is how much I normally wobble around that average (the standard deviation).
- So **z** says how many standard deviations away from normal I am right now. For example, if my resting heart rate averaged 70 with a spread of 5, a reading of 80 would be z = 2.

Then only the part beyond 2 standard deviations counts as distance:

`distance = max(|z| − 2, 0)`

- **|z|** ignores direction, since being too high or too low both count.
- **− 2** is the dead zone: anything within 2 standard deviations of normal is just baseline and just general daily mini movements even when stationary (moving a cup, talking, etc) so it counts as 0.
- **max(…, 0)** keeps it from going negative.

So z = 1.5 gives a distance of 0 (calm, nothing to fix), and z = 3 gives a distance of 1 (one standard deviation past normal).

Because ordinary standard deviations no longer count, starting an exercise is worth less on average: the typical reward fell from 0.41 to 0.25. So I resized the costs by the same rule, multiplying by 0.25 ÷ 0.41 ≈ 0.6. That gave a more balanced agent:

- **It passed the rule:** it scored 0.14 of the best plan against −0.02 for always-act, a gap of 0.16 (the bar was 0.03).
- **It stays quiet when I'm calm**, acts about 1.6 times an hour instead of almost 5, and becomes likely to act when my heart rate is clearly up.
- It still reaches only about 14% of the best possible plan, because it reacts rather than anticipates. That's what the look-ahead fix is for.

The last check is a live session with a stress task that actually raises my heart rate, since counting backwards never did.

## What I'm working on next

1. **Test it on real stress.** A live session with a stronger stress task, so I can see whether the agent acts when I actually need it, not just whether it stays quiet when I don't.
2. **Weight the reward toward what my hardware can trust.** Heart rate is the only signal I've checked against a reference; heart-rate variability is unvalidated and the sweat sensor broke. I'll test 60% heart rate, 40% heart-rate variability as a separate model, so there are no confounding variables.
3. **Give the agent a look ahead.** It only sees the present. If it knew a stress block was coming, like a meeting I've already planned, it could save an exercise for when I'll need it.
4. **Replace borrowed effect sizes with measured ones.** The 24-trial randomized study on me (paced breathing versus the sigh versus sitting quietly) is in progress, with the analysis fixed in advance.

## Where it fails

- One person, and models trained with one seed.
- The simulator's effects come from papers. Two are weak: one was read off a figure, and the sigh's was borrowed from paced breathing.
- The original PPO doesn't beat a simple hand-written rule, and with 9 people the gap to the blind strategy isn't statistically clear.
- Heart-rate variability on my hardware has no reference device, so it is unvalidated.
- The dead zone, the resized costs and the final training settings were chosen after seeing the checks, and tested with one seed, so the final agent is exploratory. It hasn't been tested live under real stress yet.
- The costs come from one trial per exercise on one person: a rough starting point, not a measured effect.

## What I took from it

A high score isn't the same as a good environment. The most useful thing I built wasn't the agent but rather the checks around it: an exact verifier, blind baselines, an exhaustive reward check, held-out people, a prediction I wrote down and tested on my own body, a replay test, and a look inside the network. Each check found a bug the one before it couldn't: a free action, then a reward that treated normal as broken, then an agent that wasn't looking.

---

# Technical details

This section describes the **Version 1 base environment** (the one scored on held-out people). The cost, dead-zone and calm-start changes above live in separate files that wrap it (`src/costs.py`, `src/calm_fix.py`), so the frozen Version 1 files are untouched. Session logs and the lab notebook contain my body data and stay private.

## Pipeline

1. **Data.** WESAD (Schmidt et al. 2018): 15 subjects, lab protocol with baseline, amusement, stress, meditation and recovery. Chest RespiBAN and wrist Empatica E4 signals. S3 is excluded; nine subjects are usable. Five are held out (S2, S8, S10, S11, S17), chosen once with a fixed random seed.
2. **State.** 16 readings per 60-second window (accelerometer in 5-second sub-windows), measured against each person's own baseline (their first 20 windows) in units of that person's baseline standard deviation, capped at plus or minus 5. 
    - **Wrist (Empatica E4), 5 features:** EDA level and trend (EDA is electrodermal activity, i.e. skin conductance, a proxy for sweat), heart rate from the BVP pulse signal, movement from the accelerometer, and skin temperature.
    - **Chest (RespiBAN), 11 features:** heart rate from ECG, HRV as RMSSD (the root mean square of successive differences between heartbeats, which tracks how variable the beat timing is), EDA level and trend, EMG level and trend (EMG is electromyography, i.e. muscle tension), breathing rate, depth and trend, skin temperature, and movement.
    
    **The condition labels (baseline, stress, amusement, meditation) are never part of the state or the reward.** The agent has to infer from the signals alone whether an action is worthwhile.
    
3. **Actions.** 7 actions, one fixed 5-minute duration each. A decision every 2 minutes. A running action locks out new choices for 10 minutes (5-minute effect plus 5-minute fade), at most 4 actions start in any rolling 60 minutes, and only "do nothing" is allowed during lockout or at the cap.
4. **Effects.** Temporary nudges on the real recording, only toward the person's baseline, never past it and never away. Sources and conversions are in `docs/simulator_spec.md`.
5. **Reward.** Per decision step, the average over two windows of the weighted gain in distance from baseline versus the real recording: HRV 35%, heart rate 25%, sweat 20%, breathing 20%. Never negative; "do nothing" is exactly 0.
6. **Agent.** A CleanRL-style PPO: categorical actor, invalid-action masking, `SyncVectorEnv`, GAE, clipping, entropy bonus, checkpointing. Final settings: entropy coefficient 0.1, 100,000 steps, 3 seeds (42, 43, 44), greedy policy at evaluation.
7. **Evaluation.** Leave-one-subject-out (LOSO) over the nine development subjects, then one final run on the five held-out subjects. The held-out subjects were opened exactly once.

## How scores are measured

**Score** = the reward the agent earned ÷ the best reward that was possible on that recording.  The best possible score is the highest total reward you could get by choosing the best set of actions, with full knowledge of the recording, under the lockout and cap. We work this out by using dynamic programming, which essentially chooses the best set of actions for a recording, to maximize total reward under the lockout and the cap. So 1.0 is perfect and 0 is nothing.

We have PPO and three baselines to compare against:

**PPO (Proximal Policy Optimization):**  It learns by trial and error which action to pick from the 16 current readings, earning reward in the simulator, and at test time it picks the highest-scoring allowed action.

- **Pro:** it needs no hand-written rules. It learns from reward alone, never sees the effects table, and still beat random clearly on people it had never seen (0.68 against 0.36 on the held-out five). The invalid-action mask lets it respect the lockout and the cap.
- **Con:** it didn't beat the simple fair rule (0.68 against 0.73), even though the rule is hand-written with the effects table. It also learns from only 9 recordings and can overfit them. Scores moved with settings and seeds (0.64 to 0.72 across seeds), and it was weak on two development people (S15, S16) with all 16 readings. It almost never picked PMR, the haptic pulse or meditation, whose cited effects are small in this world.

**Settings used:** entropy 0.1, 100,000 steps, 3 seeds, trained on all 9 usable people for the final run, picking the top-scoring allowed action at evaluation.

Why these settings:

- **Entropy 0.1:** it sits in the middle of the flat region (0.01 gave 0.52, 0.05 gave 0.56, 0.1 gave 0.57 and 0.2 gave 0.58). The differences between 0.05 and 0.2 are within noise, so we took the middle.
- **100,000 steps:** in one early run, training plateaued around 40,000 steps and early stopping didn't help, so 100,000 is comfortably past the plateau without extra tuning.
- **3 seeds:** the same setup moves about 0.02 between seeds, so three runs show whether a result is stable and not luck.
- **All 9 usable people for the final run:** we chose our settings with leave-one-subject-out, then trained the final model on everyone, because 9 recordings is already few. We did not test this choice separately.
- **Top-scoring allowed action at evaluation:** it gives one repeatable answer per situation instead of a random draw, and the mask keeps it from picking blocked actions.

A caveat: the PPO's score tells us how well it learned the simulator's rules. It says nothing about whether the actions help real people.

- **Random:** picks any allowed action at random.
    - **Pro:** it's the floor, showing what pure guessing earns, so any real learning has something to beat.
    - **Con:** it's a weak comparison. Beating random only shows the agent learned something, not that it learned much, and it doesn't score 0 because the reward is never negative.
    
- **Fair rule:**  hand-written baseline that, at each decision, picks the action whose cited effect would help the most if the person's current readings stayed the same for the next 10 minutes, using only what the agent sees and no future data.
    - **Pro:** it's the honest test of whether learning added anything beyond common sense, because it sees the same inputs as the agent and uses the same cited effects.
    - **Con:** it isn't a pure no-knowledge baseline. It already uses the effects table, which is much of what the simulator contains, so it can look strong.
- **Hindsight yardstick:** picks each action using the real next 10 minutes, which no live agent can know, so it's a ruler to measure against and not a goal.
    - **Pro:** it shows how much headroom exists, because it's the best you could do with perfect knowledge of the next 10 minutes. It shows whether the agent's score is close to the ceiling or far from it.
    - **Con:** no live agent can reach it, so it can make a decent score look weak, and a reader may mistake it for a target. We have to label it a yardstick, as the README text does.

The same setup moves by about 0.02 between seeds, so differences under 0.03 are called "no clear change".

## Reward Schematics

**What the agent is rewarded for:** getting the person's body closer to their own normal. Every 2 minutes, the simulator compares two versions of the same minutes: the real recording, and the copy nudged by the action the agent picked. The reward is how much closer to baseline the nudged copy is, averaged over those two one-minute windows. 

**Four signals count**, each measured as distance from that person's own baseline (their first 20 minutes) in units of their own baseline spread, capped at 5:

| Signal | Sensor | Weight |
| --- | --- | --- |
| HRV (RMSSD) | chest ECG | 35% |
| Heart rate | chest ECG | 25% |
| Sweat (EDA) | wrist | 20% |
| Breathing rate | chest | 20% |

The weights are our own design choice, not from a paper, and they were sensitivity-tested.

**Formula:** reward = Σ weight × ( |distance, real| − |distance, nudged| ), averaged over the two windows.

- **distance, real:** how far the person's real reading is from their own normal, in baseline spreads. For example, the real heart rate is 2 spreads above normal.
- **distance, nudged:** the same distance after the action's effect, say 1.5 spreads above normal.
- **real minus nudged:** how much closer the action got them. 2 − 1.5 = 0.5.
- **× weight:** that gain counts as much as its signal matters. Heart rate has a weight of 0.25, so 0.5 × 0.25 = 0.125.
- **Σ (sum):** do this for all four signals (HRV, heart rate, sweat, breathing) and add them up.
- **Averaged over the two windows:** a decision step covers 2 minutes, so the reward is the average of the two minutes' totals.

### Properties:

- **Do nothing earns exactly 0**, because then the nudged copy equals the real recording.
- **The reward is never negative.** Effects only move readings toward baseline, never past it and never away. That's why random scores about 0.4 and not 0, and why the cap on actions per hour keeps "do nothing" competitive.
- **Condition labels (baseline, stress, amusement, meditation) never enter the reward.** They're used only to build the simulator and check the results.

## Results (simulation results)

| Readings used | PPO | Fair rule | Hindsight | Random |
| --- | --- | --- | --- | --- |
| 16-readings used | 0.68 | 0.73 | 0.78 | 0.36 |

Seeds for the 16-reading model: 0.64 / 0.72 / 0.67. The 16-reading model mostly chose "do nothing", then calming audio, physiological sigh and paced breathing; guided meditation and haptic pulse were chosen once each across all runs, and progressive muscle relaxation never.

A 4-reading model that sees only what my hardware will measure (chest heart rate, chest HRV, and sweat level and trend) scored 0.66 in leave-one-subject-out on the nine development people. On the five held-out people the deployed version of this model (one seed, 42) scored 0.71 of the best possible score, against 0.78 for the hindsight yardstick and 0.28 for random. That was a second use of the held-out people (the first run only covered the 16-reading and watch-only models), it is one seed with no error bar, and it is a simulation result. Details in `results/summary.md`. Aggregate numbers for every run are in `results/summary.md`.

## Where Version 1 fails (details)

The held-out set is the 5 people (S2, S8, S10, S11, S17) we set aside and never opened during development, so we could test the final agent once on people it had never seen.

- **The PPO scored below the simple rule:** 0.68 versus 0.73 on held-out. The agent learned something real (it beats random and "do nothing" on all five held-out people), but a hand-written rule using only the current readings does better.
- **Large spread between people:** Five held-out people is a small sample.
- **Two development people were weak with the 16-reading model.** The simple rule did much better on them. Their wrist sweat sits at the cap for most of the recording. The 4-reading hardware-matched model recovers them. The cause is not proven.
- **Three actions are almost never chosen** (PMR never; haptic pulse and guided meditation once each on held-out). Their cited effects are small next to breathing and calming audio in this practice world. This says nothing about whether they help real people.
- **The held-out result cannot be reused as a fair test.** It was opened once for the 16-reading and watch-only models. The 4-reading hardware model was scored on the same five people afterwards (a labeled second use); any further change can only be checked on the nine development people.
- **Training plateaus by about 40,000 steps** and the critic can memorize the few training recordings. A plausible but untested reason the 4-reading model scores higher is less overfitting.
- **Several effects are estimates**, borrowed or converted (next section).
- **The reward never penalizes acting,** so a blind "always act" schedule comes close to PPO, and PPO acts at the maximum rate, in simulation and on real data (see "The reward hack" above).
- **Version 2 is one person,** one deployed model trained with one seed, with HRV and sweat unvalidated.
- **No result here shows the actions help real people.**

## Citations vs Assumptions

**Cited (details in `docs/simulator_spec.md`):**

- **Effects:** paced breathing on HRV and breathing rate (You et al. 2021); calming audio on HRV, heart rate, breathing and sweat (Kumpulainen et al. 2025, plus a sweat-recovery study listed in the spec); PMR and haptic pulse on sweat (studies listed in the spec).
- **Methods:** beat detection by Pan and Tompkins 1985 through NeuroKit2 (v0.2.13), with artifact correction (Lipponen and Tarvainen 2019); breath detection (Khodadad et al. 2018, published for impedance tomography); HRV (Pham et al. 2021); window sizes (WESAD paper, Sec. 4.1).

**Our own choices, not from papers:**

- Reward weights.
- Cap of 4 actions per hour (idea from Liao et al. 2020, HeartSteps).
- Baseline readings capped at plus or minus 5.
- 20-minute baseline, 2-minute decision step, 10-minute lockout, one 5-minute duration for every action.
- Turning published effect sizes (eta-squared, Hedges' g) into shifts in a person's own baseline spreads.
- Stand-ins and estimates: the sigh borrows paced breathing's numbers; the meditation effect is read off a figure; the PMR conversion is rough; the haptic effect uses response counts.
- The paced-breathing effect we use was measured with a visual pacer; I'm delivering it by audio, so the effect may differ
- Blank effect cells mean "no effect, not tested."
- The breathing-rate drop counts only after the paced-breathing block, not during it, because the in-block drop is just the instructed pacing. Counting it makes an easier, breathing-dominated world, not a better agent.

## How to reproduce

Two environments are used:

- `.venv`: NeuroKit2 0.2.13, numpy 2.5.3, pandas 2.3.3, gymnasium 1.4.0 (data processing and tests).
- `python3.10`: torch 2.13.0, gymnasium 1.3.0, numpy 1.26.4 (training and evaluation).

`requirements-data.txt` and `requirements-train.txt` list the installed versions. The tests use the processed WESAD files, so they cannot run without the data download.

**WESAD data is not included.** Download it from the official source and only load `.pkl` files from that download (pickle safety). Models, run logs, audio and per-person result files are also not included.

Pipeline order: `src/export_subject.py` → `src/build_features.py` → `src/make_split.py` and `src/make_val_split.py` (already frozen) → training through `wesad_ppo.py` → evaluation through `src/loso.py`, `src/eval_policy.py`, `src/oracle.py`.

```
# tests (79 pass with the WESAD data processed locally)
.venv/bin/python -m pytest tests -q

# LOSO run
python3.10 src/loso.py --steps 100000 --seeds 42 43 44 --extra "--ent-coef 0.1"
```

The one-time held-out run is `python3.10 src/final_eval.py --confirm OPEN-HELD-OUT-ONCE`. It has already been used; a guard refuses a repeat unless `--second-run` is passed. It is documented for transparency and is not meant to be rerun to improve a score. `frozen_files.json` holds SHA-256 fingerprints of the files that were frozen before that run, and a test fails if any change.

The cost and calm-fix experiments (exploratory, 2026-11-27; details and every number in `docs/simulator_spec.md`, section "A cost per exercise"):

```
# cost only (pilot costs), deployed model's frozen settings
python3.10 src/train_cost.py --subjects S4,S5,S6,S7,S9,S13,S14,S15,S16 --features chest_hr,chest_hrv_rmssd,wrist_eda_level,wrist_eda_trend --total-timesteps 100000 --seed 42 --ent-coef 0.1 --checkpoint-every 0

# final exploratory agent: dead zone 2 + costs x0.6 + calm starts, 500,000 steps, entropy 0.01
COST_SCALE=0.6 DEAD_ZONE=2 python3.10 src/train_calm_fix.py --subjects S4,S5,S6,S7,S9,S13,S14,S15,S16 --features chest_hr,chest_hrv_rmssd,wrist_eda_level,wrist_eda_trend --total-timesteps 500000 --seed 42 --ent-coef 0.01 --checkpoint-every 0

# leave-one-person-out rule check (beat always-act by > 0.03)
COST_SCALE=0.6 DEAD_ZONE=2 python3.10 src/loso_calm_fix.py
```

The hardware side: firmware in `firmware/05_ecg_gsr_stream`, the live app in `src/live_app.py` and `app/`, the decision engine in `src/live_engine.py`, shadow replays in `src/shadow_eval.py` and `src/llm_shadow.py`, mini-trials in `src/minitrial.py`. This is not a medical device and not medical advice. The ECG board is only used with the laptop on battery, never on mains power with electrodes on the body.

## License

All rights reserved.

## Citations

Full list in `docs/simulator_spec.md`. Named in this README:

- Schmidt et al. 2018, WESAD, ICMI.
- Pan and Tompkins 1985.
- Lipponen and Tarvainen 2019.
- Khodadad et al. 2018.
- Pham et al. 2021.
- You et al. 2021.
- Kumpulainen et al. 2025.
- Borchardt and Zoccola 2018.
- Balban et al. 2023.
- Liao et al. 2020 (HeartSteps).