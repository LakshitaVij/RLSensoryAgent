"""Live-signal processing, checked against real WESAD data (wrist pulse signal) and hand arithmetic. No synthetic recordings."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = sorted(str(d) for d in (ROOT / "src").iterdir() if d.is_dir() and not d.name.startswith("_"))
import live_signals as ls
from ppg_features import window_beat_table

SID = "S5"


def _bvp(minutes):
    b = pd.read_csv(ROOT / "data" / "clean" / SID / "wrist_bvp_64Hz.csv")["bvp_raw"].to_numpy()
    return b[: 64 * 60 * minutes]


def test_resistance_formula_matches_hand_arithmetic():
    # reading 2048 of 4096 -> x = 512 on the formula's scale; cal 700: ((1024 + 1024) * 10000) / (700 - 512) = 20480000 / 188
    r = ls.gsr_resistance_ohm([2048], 700)[0]
    assert r == pytest.approx(20480000 / 188)
    assert ls.conductance_uS(r) == pytest.approx(1e6 / r)
    assert np.isnan(ls.gsr_resistance_ohm([3000], 700)[0])           # reading above the calibration value: undefined, not guessed


def test_method_reproduces_the_training_heart_rate_exactly_on_the_whole_recording():
    feats = pd.read_csv(ROOT / "data" / "features" / f"{SID}_features.csv")
    b = pd.read_csv(ROOT / "data" / "clean" / SID / "wrist_bvp_64Hz.csv")["bvp_raw"].to_numpy()
    hr, rmssd, nb = window_beat_table(b, 64)
    n = min(len(hr), len(feats))
    assert np.allclose(hr[:n], feats["raw_wrist_hr"].to_numpy()[:n], equal_nan=True, atol=1e-6)


def test_causal_live_heart_rate_stays_in_a_loose_range_of_the_training_value():
    """KNOWN LIMIT: the artifact correction in training saw the whole recording, a live session only sees the past, so a minute's heart rate
    differs (on S5, first 30 minutes: median 3 bpm, max about 10 bpm). This is a loose sanity bound set from that observation, not a goal."""
    feats = pd.read_csv(ROOT / "data" / "features" / f"{SID}_features.csv")
    b = pd.read_csv(ROOT / "data" / "clean" / SID / "wrist_bvp_64Hz.csv")["bvp_raw"].to_numpy()
    for w in (2, 8, 15):
        hr, _, _ = window_beat_table(b[: 64 * 60 * (w + 1)], 64)
        assert abs(hr[w] - feats["raw_wrist_hr"].iloc[w]) < 12


def test_stream_buffer_returns_one_reading_per_completed_minute():
    sig = _bvp(4)
    buf = ls.StreamBuffer(window_beat_table, fs=64, channel="ir", gsr_cal10=None)
    for i, v in enumerate(sig):
        buf.add_sample(v, v, 0)
        if i == 64 * 60 * 2 - 1:
            assert len(buf.new_windows()) == 2
    rest = buf.new_windows()
    assert len(rest) == 2 and all(r["chest_hrv_rmssd"] is None for r in rest)
    assert all(r["wrist_eda_level"] is None for r in rest)            # no sweat calibration given: sweat stays missing, not guessed
    assert all(r["chest_hr"] is not None and 40 < r["chest_hr"] < 140 for r in rest)


def test_live_files_read_no_held_out_data():
    for name in ("live_signals.py", "ppg_features.py"):
        text = next((ROOT / "src").rglob(name)).read_text()
        assert "heldout" not in text and "splits.json" not in text
