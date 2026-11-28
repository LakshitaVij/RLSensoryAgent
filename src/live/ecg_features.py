"""ECG features for the live app (runs in the .venv with NeuroKit2 0.2.13, the version used for the training features).

Same method as src/data/build_features.py for the chest ECG: nk.ecg_clean(method="pantompkins1985"), nk.ecg_peaks(method="pantompkins1985",
correct_artifacts=True) (Lipponen and Tarvainen 2019) on the whole signal so far, then the existing beat_stats (each beat interval goes to the
60-second window that holds its second beat). No thresholds of our own. The lead-off rule (a window with more than 20% lead-off samples gives
no heart rate and no RMSSD) is applied by the caller in live_signals.py.
CLI (used by the app): ecg_features.py <signal.npy> <sampling_rate>  ->  JSON {"hr": [...], "rmssd": [...], "n_beats": [...]}
Note (test A3, docs/test_design.md section 10): heart rate is stable when the rate is reduced from 700 to 250 Hz, RMSSD is not.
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
    ecg = nk.ecg_clean(sig, sampling_rate=fs, method="pantompkins1985")
    _, info = nk.ecg_peaks(ecg, sampling_rate=fs, method="pantompkins1985", correct_artifacts=True)
    return beat_stats(info["ECG_R_Peaks"], fs, n_win)


if __name__ == "__main__":
    sig = np.load(sys.argv[1])
    hr, rmssd, nb = window_beat_table(sig, float(sys.argv[2]))
    clean = lambda a: [None if not np.isfinite(x) else float(x) for x in a]
    print(json.dumps({"hr": clean(hr), "rmssd": clean(rmssd), "n_beats": [int(x) for x in nb]}))
