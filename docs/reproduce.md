# How to reproduce

Back to the [main README](../README.md).

Two environments are used:

- `.venv`: NeuroKit2 0.2.13, numpy 2.5.3, pandas 2.3.3, gymnasium 1.4.0 (data processing and tests).
- `python3.10`: torch 2.13.0, gymnasium 1.3.0, numpy 1.26.4 (training and evaluation).

`requirements-data.txt` and `requirements-train.txt` list the installed versions. The tests use the processed WESAD files, so they cannot run without the data download.

**WESAD data is not included.** Download it from the official source and only load `.pkl` files from that download (pickle safety). Models, run logs, audio and per-person result files are also not included.

Pipeline order: `src/data/export_subject.py` → `src/data/build_features.py` → `src/data/make_split.py` and `src/data/make_val_split.py` (already frozen) → training through `wesad_ppo.py` → evaluation through `src/eval/loso.py`, `src/eval/eval_policy.py`, `src/eval/oracle.py`.

```
# tests (79 pass with the WESAD data processed locally)
.venv/bin/python -m pytest tests -q

# LOSO run
python3.10 src/eval/loso.py --steps 100000 --seeds 42 43 44 --extra "--ent-coef 0.1"
```

The one-time held-out run is `python3.10 src/eval/final_eval.py --confirm OPEN-HELD-OUT-ONCE`. It has already been used; a guard refuses a repeat unless `--second-run` is passed. It is documented for transparency and is not meant to be rerun to improve a score. `frozen_files.json` holds SHA-256 fingerprints of the files that were frozen before that run, and a test fails if any change.

## Version 2 experiments (exploratory)

Details and every number: [`simulator_spec.md`](simulator_spec.md), section "A cost per exercise".

```
# cost only (pilot costs), the deployed model's frozen settings
python3.10 src/train/train_cost.py --subjects S4,S5,S6,S7,S9,S13,S14,S15,S16 --features chest_hr,chest_hrv_rmssd,wrist_eda_level,wrist_eda_trend --total-timesteps 100000 --seed 42 --ent-coef 0.1 --checkpoint-every 0

# final exploratory agent: dead zone 2 + costs x0.6 + calm starts, 500,000 steps, entropy 0.01
COST_SCALE=0.6 DEAD_ZONE=2 python3.10 src/train/train_calm_fix.py --subjects S4,S5,S6,S7,S9,S13,S14,S15,S16 --features chest_hr,chest_hrv_rmssd,wrist_eda_level,wrist_eda_trend --total-timesteps 500000 --seed 42 --ent-coef 0.01 --checkpoint-every 0

# leave-one-person-out check (beat always-act by more than 0.03)
COST_SCALE=0.6 DEAD_ZONE=2 python3.10 src/eval/loso_calm_fix.py

# shadow replay of a logged live session (logs are private, not in the repo)
python3.10 src/eval/shadow_eval.py logs/session_<stamp>_live.jsonl
```

## Live sessions

Board: [`firmware/`](../firmware/). App: `python3.10 src/live/live_app.py`, then open http://127.0.0.1:8765. Session rules: [`session_protocol.md`](session_protocol.md). The ECG board is only used with the laptop on battery, never on mains power with electrodes on the body.
