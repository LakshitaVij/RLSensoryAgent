"""Pulse-signal features for the live app (runs in the .venv that has NeuroKit2 0.2.13, the version used for the training features).

Same method as src/data/build_features.py for the wrist pulse signal: nk.ppg_clean(method="elgendi") then
nk.ppg_peaks(method="elgendi", correct_artifacts=True) on the whole signal so far; each beat interval is assigned to the
60-second window that holds its second beat (beat_stats is reused, not copied). No thresholds of our own.
CLI (used by the app): ppg_features.py <signal.npy> <sampling_rate>  ->  JSON {"hr": [...], "rmssd": [...], "n_beats": [...]}
Per-window values are NaN (null) when there are too few beats.
"""
import json
import sys
from pathlib import Path

import neurokit2 as nk
import numpy as np

sys.path[:0] = sorted(str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir() and not d.name.startswith("_"))
from build_features import beat_stats, WIN_S


def window_beat_table(signal, fs):
    sig = np.asarray(signal, float)
    n_win = int(len(sig) // (fs * WIN_S))
    ppg = nk.ppg_clean(sig, sampling_rate=fs, method="elgendi")
    _, info = nk.ppg_peaks(ppg, sampling_rate=fs, method="elgendi", correct_artifacts=True)
    hr, rmssd, nb = beat_stats(info["PPG_Peaks"], fs, n_win)
    return hr, rmssd, nb


if __name__ == "__main__":
    sig = np.load(sys.argv[1])
    hr, rmssd, nb = window_beat_table(sig, float(sys.argv[2]))
    clean = lambda a: [None if not np.isfinite(x) else float(x) for x in a]
    print(json.dumps({"hr": clean(hr), "rmssd": clean(rmssd), "n_beats": [int(x) for x in nb]}))
