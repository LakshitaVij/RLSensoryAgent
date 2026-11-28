"""The serial reader, fed with real WESAD pulse data formatted like the ESP32's stream (no board needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = sorted(str(d) for d in (ROOT / "src").iterdir() if d.is_dir() and not d.name.startswith("_"))
import live_sensor as lsn
from ppg_features import window_beat_table


def test_parse_line_accepts_samples_and_rejects_the_rest():
    assert lsn.parse_line("S,1234,50000,60000,2048\n") == (1234, 50000.0, 60000.0, 2048.0)
    assert lsn.parse_line("# stream v1 sps=100") is None
    assert lsn.parse_line("S,12,abc,1,2") is None and lsn.parse_line("S,1,2,3") is None


def test_reader_turns_a_stream_into_minute_readings_and_saves_raw_samples(tmp_path):
    b = pd.read_csv(ROOT / "data" / "clean" / "S5" / "wrist_bvp_64Hz.csv")["bvp_raw"].to_numpy()[: 64 * 60 * 3]
    lines = ["# stream v1 sps=64 cols=S,millis,red,ir,gsr12\n"] + [f"S,{int(i * 1000 / 64)},{v},{v},0\n" for i, v in enumerate(b)]
    got, notes = [], []
    r = lsn.Reader(iter(lines), got.append, notes.append, lambda: False, tmp_path / "raw.csv", gsr_cal10=None, fs=64, heart=window_beat_table)
    r.run()
    assert len(got) == 3 and all(w["chest_hrv_rmssd"] is None for w in got) and not notes
    assert pd.read_csv(tmp_path / "raw.csv").shape[0] == len(b)


def test_reader_stops_when_asked(tmp_path):
    r = lsn.Reader(iter(["S,1,1,1,1\n"] * 50), lambda w: None, lambda n: None, lambda: True, tmp_path / "raw.csv", fs=64, heart=window_beat_table)
    r.run()
    assert pd.read_csv(tmp_path / "raw.csv").shape[0] == 0
