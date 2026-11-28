# Session protocol v2 (DRAFT, Version 2 pilot on Lakshita; rewritten 2026-10-28 for five sessions; changed 2026-11-11 to three counted sessions, see section 11 of docs/test_design.md)

A small pilot on one person, not proof and not medical advice. Everything marked "our choice" is a labeled design decision made before the first real session and not tuned afterwards.

## What it can and cannot tell us
- **Can:** whether the agent behaves sensibly on me: does it act during my stressed stretches and stay quiet during calm ones? (My known state is used only to check afterwards, never given to the agent.) Readings, decisions and timing are shown side by side.
- **Cannot:** whether the exercises help me. A session has room for at most 4 actions (10-minute lockout, cap of 4 per hour), so the counted sessions give at most about 12 action moments in total (three sessions after 2026-11-11). That is too few to separate an effect from normal ups and downs. Any act-versus-skip comparison is described as exploratory.

## Practice session (decided 2026-10-28)
One practice session comes first and does not count (it catches wiring, audio and timing problems). Then the counted sessions: THREE (patterns 1, 3 and 5), decided 2026-11-11 (it was five). Four sessions in total.

## One session (60 minutes, seated)
- **Minutes 0-20: baseline.** Calm, seated, neutral reading material. The agent only records. This is my baseline for the session.
- **Minutes 20-60: the agent is live,** deciding every 2 minutes (10-minute lockout, at most 4 actions per hour).
- **Blocks between minute 20 and 60** are STRESS (counting backwards from 2023 in steps of 17, starting over after a mistake, in repeated 2-minute rounds with a short pause between rounds; mild, and I can stop any time; decided 2026-11-07) or CALM (reading), following the session's pattern below. Block boundaries are written down in advance and marked in the log by me.
- **Self-rating at minutes 20, 40 and 60:** arousal and valence, 1 to 9 (SAM-style; the scale is our choice).
- Before a session: no caffeine and no strenuous exercise in the hour before (as in the WESAD protocol).

## The session patterns (our choice; order randomized across days). Counted sessions from 2026-11-11: patterns 1, 3 and 5 only; patterns 2 and 4 are not used
| Session | Minutes 20-60 |
|---|---|
| 1 | stress 20, calm 20 |
| 2 | calm 20, stress 20 |
| 3 | stress 10, calm 10, stress 10, calm 10 |
| 4 | calm 10, stress 10, calm 10, stress 10 |
| 5 | calm 40 (a control: the agent should do almost nothing) |

## No coin flip (decided 2026-10-28)
Every exercise the agent picks is played. There is no act-or-skip randomization, because the counted sessions give too few action moments for a comparison. The write-up says so and makes no claim about whether the exercises help.

## Safety and stop rules
- **A stop button always works.** If I feel dizzy, light-headed, panicky, chest pain or unwell, I press it and the session ends. I do not make up a stopped session.
- Slow breathing can cause light-headedness in some people. Check with a doctor first if I have a heart condition or am pregnant. Skip a session when ill.
- Keep the stress task mild and short. A solo essay is a weaker stressor than the lab's public-speaking test, so the agent may see little change; that is a finding, not a failure.
- **Power:** the ECG board runs on a battery only, never on a mains-connected computer, with electrodes on the body. As a precaution, the laptop is off its wall charger while any sensor touches my skin (this goes beyond what the sources I found cover for the MAX30102 and sweat sensor).

## What is logged (my laptop only)
Raw sensor signals, the 60-second windows, the agent's choice at each decision, the audio played, block start and end marks, my self-ratings, and any stop. Logs are never published. No body data goes on the website or into the repo.

## Outcome and analysis (fixed now)
- **Main output per session:** a timeline of the readings (heart rate and sweat; HRV only once the ECG arrives and only if trustworthy), the stress and calm bands, and every decision the agent made.
- **Behaves-sensibly check:** the share of the agent's decisions that were exercises during stress blocks versus calm blocks, across sessions, plus whether session 5 (all calm) stayed quiet.
- **After each exercise:** the change in my distance from the session baseline over the 10 minutes after the decision, reported descriptively with no comparison group.
- Every session is reported. A session is dropped only for sensor failure or a stop, and each drop is listed with its reason.
- **Bar for "behaves sensibly" (fixed 2026-10-28, before any session; Lakshita's choices):** all three must hold.
  1. **Calm control:** in the all-calm session (pattern 5) the agent plays at most 1 exercise.
  2. **Stress response (changed 2026-11-11 for three sessions):** in BOTH sessions that have stress blocks (patterns 1 and 3), the agent plays at least one exercise during a stress block or within 10 minutes after it ends (the 10 minutes is our choice). It was: at least 3 of the 4 stress sessions.
  3. **Contrast:** across all three counted sessions, exercises per minute during stress blocks are higher than during calm blocks (live minutes only; the 20-minute baseline is excluded).
  Sessions dropped for sensor failure or a stop are listed and left out of the counts. If any of the three fails, we report which one failed. Passing means only that the agent behaved sensibly in these three sessions. It makes no claim that the exercises help.

## Sensors, checklist and drop rule (decided 2026-11-07; details in `docs/test_design.md`)
- Sensing: AD8232 ECG (heart rate; HRV logged but unvalidated and not fed to the agent unless the no-HRV check in the test design fails) and the Grove sweat sensor, on the ESP32; wires are taped, not soldered. Heart rate is checked against the Apple Watch and a manual pulse count before any session (test C1).
- Start-of-session checklist ticked in the app: pads and wires pushed in and taped, electrode flags clear for 1 minute, sweat calibration reading taken, laptop off its charger, no caffeine or hard exercise in the last hour, feeling well.
- A minute with more than 20% electrode-off samples has no heart rate. A counted session is dropped if more than 20% of its minutes have no valid heart rate; each drop is listed with its reason.
- The three sessions come before the 24 mini-trials (which test whether the exercises themselves calm me, with no agent).
