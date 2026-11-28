"""Reads the ESP32's sample stream over USB serial and turns it into one-minute readings for the app (run with python3.10; pyserial).

Heart-rate processing runs in the .venv (NeuroKit2 0.2.13) through src/live/ppg_features.py, so nothing new is installed.
Every raw sample is also saved to logs/raw_<time>.csv (local only) so a session can be reprocessed later with better settings.
"""
import csv
import glob
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

import live_signals as ls

ROOT = Path(__file__).resolve().parents[2]
VENV_PY = ROOT / ".venv" / "bin" / "python"


def heart_fn(signal, fs):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "sig.npy"
        np.save(p, np.asarray(signal, float))
        out = subprocess.run([str(VENV_PY), str(ROOT / "src" / "live" / "ppg_features.py"), str(p), str(fs)], capture_output=True, text=True, timeout=180)
    if out.returncode != 0:
        raise RuntimeError("heart-rate processing failed: " + out.stderr[-400:])
    j = json.loads(out.stdout)
    arr = lambda k: np.array([np.nan if v is None else v for v in j[k]], float)
    return arr("hr"), arr("rmssd"), np.array(j["n_beats"], int)


def list_ports():
    return sorted(glob.glob("/dev/cu.usbmodem*"))


def parse_line(line):
    """'S,<ms>,<red>,<ir>,<gsr>' -> (ms, red, ir, gsr) or None for comments and damaged lines."""
    if not line.startswith("S,"):
        return None
    parts = line.strip().split(",")
    if len(parts) != 5:
        return None
    try:
        return int(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
    except ValueError:
        return None


class Reader(threading.Thread):
    """Feeds samples into a StreamBuffer; calls on_window(readings) per finished minute and on_note(text) for problems."""

    def __init__(self, lines, on_window, on_note, should_stop, raw_path, gsr_cal10=None, channel="ir", fs=ls.SPS, heart=heart_fn):
        super().__init__(daemon=True)
        self.lines, self.on_window, self.on_note, self.should_stop = lines, on_window, on_note, should_stop
        self.raw_path, self.buf = raw_path, ls.StreamBuffer(heart, fs=fs, channel=channel, gsr_cal10=gsr_cal10)
        self.fs, self.bad, self.t_first = fs, 0, None
        self.checked_rate = False

    def run(self):
        try:
            with open(self.raw_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["millis", "red", "ir", "gsr12"])
                for raw in self.lines:
                    if self.should_stop():
                        return
                    line = raw.decode(errors="replace") if isinstance(raw, bytes) else raw
                    s = parse_line(line)
                    if s is None:
                        self.bad += 1
                        if line.startswith("# ERROR"):
                            self.on_note(line.strip())
                        continue
                    ms, red, ir, gsr = s
                    w.writerow([ms, red, ir, gsr])
                    self.t_first = ms if self.t_first is None else self.t_first
                    if not self.checked_rate and len(self.buf.ir) == 10 * self.fs:
                        self.checked_rate = True
                        seconds = (ms - self.t_first) / 1000.0
                        rate = (len(self.buf.ir) - 1) / seconds if seconds > 0 else 0
                        if abs(rate - self.fs) > 0.05 * self.fs:
                            self.on_note(f"sample rate looks like {rate:.1f} per second, not {self.fs}: windows will not be 60 s long")
                    self.buf.add_sample(red, ir, gsr)
                    for win in self.buf.new_windows():
                        self.on_window(win)
        except Exception as e:                                  # report, never hide
            self.on_note(f"sensor reader stopped: {e}")


def serial_lines(port):
    import serial                                                # pyserial, in the python3.10 environment
    ser = serial.Serial(port, 115200, timeout=1)
    try:
        while True:
            try:
                raw = ser.readline()
                yield raw if raw else ""                         # "" lets the caller check should_stop while the line is quiet
                continue
            except (OSError, serial.SerialException) as e:
                lost_at = time.time()
                yield f"# ERROR USB link lost ({e}); reconnecting. Samples in the gap are lost, never filled in."
            try:
                ser.close()
            except Exception:
                pass
            # one note at the drop and one at the return; the seq gap counts the lost samples
            while True:
                yield ""
                time.sleep(1)
                candidates = [port] + [p for p in list_ports() if p != port]
                for p in candidates:
                    try:
                        ser = serial.Serial(p, 115200, timeout=1)
                        port = p
                        break
                    except Exception:
                        ser = None
                if ser is not None:
                    yield f"# ERROR USB link back after {time.time() - lost_at:.0f} s on {port}"
                    break
    finally:
        try:
            ser.close()
        except Exception:
            pass


# ---- ECG stream (firmware/05_ecg_gsr_stream): "E,seq,micros,ecg12,lo,gsr12" at 250 samples per second ----
def _make_heart_fn(script):
    def fn(signal, fs):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sig.npy"
            np.save(p, np.asarray(signal, float))
            out = subprocess.run([str(VENV_PY), str(ROOT / "src" / "live" / script), str(p), str(fs)], capture_output=True, text=True, timeout=240)
        if out.returncode != 0:
            raise RuntimeError("heart-rate processing failed: " + out.stderr[-400:])
        j = json.loads(out.stdout)
        arr = lambda k: np.array([np.nan if v is None else v for v in j[k]], float)
        return arr("hr"), arr("rmssd"), np.array(j["n_beats"], int)
    return fn


ecg_heart_fn = _make_heart_fn("ecg_features.py")


def parse_ecg_line(line):
    """'E,<seq>,<micros>,<ecg>,<lo>,<gsr>' -> (seq, micros, ecg, lo, gsr) or None for comments and damaged lines."""
    if not line.startswith("E,"):
        return None
    parts = line.strip().split(",")
    if len(parts) != 6:
        return None
    try:
        return int(parts[1]), int(parts[2]), float(parts[3]), int(parts[4]), float(parts[5])
    except ValueError:
        return None


class EcgReader(threading.Thread):
    """Feeds the ECG stream into an EcgBuffer. Lost lines (a gap in seq) are counted and reported, never filled in.
    The measured rate (from the board's micros) is checked once after 10 seconds. on_window(readings) per finished minute; on_note(text) for problems."""

    def __init__(self, lines, on_window, on_note, should_stop, raw_path, gsr_cal10=None, hrv_mode="missing", fs=ls.ECG_SPS, heart=ecg_heart_fn):
        super().__init__(daemon=True)
        self.lines, self.on_window, self.on_note, self.should_stop, self.raw_path = lines, on_window, on_note, should_stop, raw_path
        self.heart = heart
        self.buf = ls.EcgBuffer(heart, fs=fs, gsr_cal10=gsr_cal10, hrv_mode=hrv_mode)
        self.fs, self.last_seq, self.lost, self.damaged, self.t_first = fs, None, 0, 0, None
        self.rate_checked, self.noted_loss = False, 0

    def reset_buffer(self):
        """Start a fresh one-minute-window buffer (the stream and the raw file continue); used at the start of each mini-trial."""
        self.buf = ls.EcgBuffer(self.heart, fs=self.fs, gsr_cal10=self.buf.cal, hrv_mode=self.buf.hrv_mode)
        self.rate_checked = True

    def run(self):
        try:
            with open(self.raw_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["seq", "micros", "ecg12", "lo", "gsr12"])
                for raw in self.lines:
                    if self.should_stop():
                        return
                    line = raw.decode(errors="replace") if isinstance(raw, bytes) else raw
                    s = parse_ecg_line(line)
                    if s is None:
                        if line.startswith("# ERROR"):
                            self.on_note(line.strip())
                        elif line.strip() and not line.startswith("#"):
                            self.damaged += 1
                        continue
                    seq, us, ecg, lo, gsr = s
                    if self.last_seq is not None and seq != self.last_seq + 1:
                        self.lost += max(0, seq - self.last_seq - 1)
                        if self.lost - self.noted_loss >= 25:
                            self.noted_loss = self.lost
                            self.on_note(f"{self.lost} lines lost so far (gap in the board's sequence numbers): timing is no longer exact")
                    self.last_seq = seq
                    self.t_first = us if self.t_first is None else self.t_first
                    w.writerow([seq, us, ecg, lo, gsr])
                    self.buf.add_sample(ecg, lo, gsr)
                    if not self.rate_checked and len(self.buf.ecg) == 10 * self.fs:
                        self.rate_checked = True
                        secs = (us - self.t_first) / 1e6
                        rate = (len(self.buf.ecg) - 1) / secs if secs > 0 else 0
                        if abs(rate - self.fs) > 0.01 * self.fs:
                            self.on_note(f"measured rate {rate:.1f} samples per second, not {self.fs}: beat timing is off by {abs(rate / self.fs - 1) * 100:.1f}%")
                    for win in self.buf.new_windows():
                        win["extras"]["lost_lines"] = self.lost
                        self.on_window(win)
        except Exception as e:                                  # report, never hide
            self.on_note(f"sensor reader stopped: {e}")
