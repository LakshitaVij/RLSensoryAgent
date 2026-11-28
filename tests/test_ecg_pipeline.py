"""ECG path (tests A2, A4, A5, A6, A7): real WESAD chest ECG only, no synthetic recordings."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = sorted(str(d) for d in (ROOT / "src").iterdir() if d.is_dir() and not d.name.startswith("_"))
import live_sensor as lsn
import live_signals as ls
from ecg_features import window_beat_table

SID = "S5"


def _ecg(minutes, fs_out=None):
    e = pd.read_csv(ROOT / "data" / "clean" / SID / "chest_700Hz.csv")["ecg_mV"].to_numpy()[: 700 * 60 * minutes]
    return e if fs_out is None else resample_poly(e, 5, 14)          # 700 -> 250 Hz


def test_a2_method_reproduces_the_training_chest_heart_rate_and_rmssd_exactly():
    feats = pd.read_csv(ROOT / "data" / "features" / f"{SID}_features.csv")
    e = pd.read_csv(ROOT / "data" / "clean" / SID / "chest_700Hz.csv")["ecg_mV"].to_numpy()
    hr, rmssd, nb = window_beat_table(e, 700)
    n = min(len(hr), len(feats))
    assert np.allclose(hr[:n], feats["raw_chest_hr"].to_numpy()[:n], equal_nan=True, atol=1e-6)
    assert np.allclose(rmssd[:n], feats["raw_chest_hrv_rmssd"].to_numpy()[:n], equal_nan=True, atol=1e-6)


def test_parse_ecg_line():
    assert lsn.parse_ecg_line("E,5,1234567,2048,0,1500\n") == (5, 1234567, 2048.0, 0, 1500.0)
    assert lsn.parse_ecg_line("# stream v2 sps=250") is None
    assert lsn.parse_ecg_line("E,5,x,1,0,1") is None and lsn.parse_ecg_line("E,1,2,3") is None


def _cnt(v):
    return 2048 + 1000 * v                                   # millivolts -> 12-bit counts, as the board sends (the rule for pinned samples reads 0 and 4095)


def _lines(sig, leadoff_from=None, drop=()):
    out = []
    for i, v in enumerate(sig):
        if i in drop:
            continue
        lo = 3 if (leadoff_from is not None and i >= leadoff_from) else 0
        out.append(f"E,{i},{int(i * 4000)},{_cnt(v):.4f},{lo},0\n")
    return out


def test_a4_a6_stream_gives_one_reading_per_minute_and_missing_sweat_without_calibration(tmp_path):
    sig = _ecg(3, 250)
    got, notes = [], []
    r = lsn.EcgReader(iter(_lines(sig)), got.append, notes.append, lambda: False, tmp_path / "raw.csv", fs=250, heart=window_beat_table)
    r.run()
    assert len(got) == 3 and not notes
    assert all(w["chest_hrv_rmssd"] is None and w["wrist_eda_level"] is None for w in got)      # HRV off by default; no sweat calibration
    assert all(w["chest_hr"] is not None and 40 < w["chest_hr"] < 140 for w in got)
    assert pd.read_csv(tmp_path / "raw.csv").shape[0] == len(sig)


def test_a5_lead_off_over_the_limit_gives_no_heart_rate_and_never_fills(tmp_path):
    sig = _ecg(3, 250)
    start = 250 * 60 + int(0.5 * 250 * 60)                       # electrodes off for the last half of minute 2 and all of minute 3? (set below)
    got = []
    # leads off from the middle of window 1: window 1 has 50% lead-off (over 20%), window 2 has 100%
    r = lsn.EcgReader(iter(_lines(sig, leadoff_from=start)), got.append, lambda n: None, lambda: False, tmp_path / "raw.csv", fs=250, heart=window_beat_table)
    r.run()
    assert got[0]["chest_hr"] is not None and got[0]["extras"]["leadoff_share"] == 0.0
    assert got[1]["chest_hr"] is None and got[1]["extras"]["hr_valid"] is False and got[1]["extras"]["leadoff_share"] == pytest.approx(0.5, abs=0.01)
    assert got[2]["chest_hr"] is None


def test_a5_short_lead_off_blip_under_the_limit_is_still_processed(tmp_path):
    sig = _ecg(2, 250)
    lines = _lines(sig)
    n_off = int(0.10 * 250 * 60)                                  # 10% of window 0 off
    for i in range(1000, 1000 + n_off):
        lines[i] = f"E,{i},{i * 4000},{_cnt(sig[i]):.4f},3,0\n"
    got = []
    lsn.EcgReader(iter(lines), got.append, lambda n: None, lambda: False, tmp_path / "raw.csv", fs=250, heart=window_beat_table).run()
    assert got[0]["extras"]["leadoff_share"] == pytest.approx(0.10, abs=0.005) and got[0]["chest_hr"] is not None


def test_a7_lost_lines_are_counted_and_reported_not_filled(tmp_path):
    sig = _ecg(2, 250)
    notes, got = [], []
    drop = set(range(500, 540))                                   # 40 lines lost
    r = lsn.EcgReader(iter(_lines(sig, drop=drop)), got.append, notes.append, lambda: False, tmp_path / "raw.csv", fs=250, heart=window_beat_table)
    r.run()
    assert r.lost == 40 and any("lost" in n for n in notes)
    assert pd.read_csv(tmp_path / "raw.csv").shape[0] == len(sig) - 40       # nothing was invented to fill the gap


def test_a2_files_read_no_held_out_data():
    for name in ("ecg_features.py", "live_sensor.py", "live_signals.py"):
        text = next((ROOT / "src").rglob(name)).read_text()
        assert "heldout" not in text and "splits.json" not in text


def test_pinned_signal_rule_5_percent_exact(tmp_path):
    """A minute with more than 5% of samples pinned at 0 or 4095 gets no heart rate or RMSSD (Lakshita approved 2026-11-14); 5% or less is processed."""
    sig = _ecg(3, 250)
    n = 250 * 60
    for share, expect_valid in ((0.10, False), (0.04, True)):
        lines = _lines(sig)
        k = int(share * n)
        for i in range(2000, 2000 + k):                          # a pinned stretch inside window 0
            lines[i] = f"E,{i},{i * 4000},4095.0000,0,0\n"
        got = []
        lsn.EcgReader(iter(lines), got.append, lambda n_: None, lambda: False, tmp_path / f"raw{share}.csv", fs=250, heart=window_beat_table).run()
        assert got[0]["extras"]["clipped_share"] == pytest.approx(share, abs=0.001)
        assert got[0]["extras"]["hr_valid"] is expect_valid
        assert (got[0]["chest_hr"] is not None) is expect_valid
