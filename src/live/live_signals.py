"""Turns the ESP32's raw sample stream into one-minute readings for the app (numpy only; no serial port, no hardware here).

Stream format from firmware/04_stream: "S,<millis>,<red>,<ir>,<gsr12>" at 100 samples per second (400/s averaged over 4, MAX30102 datasheet Table 3).
Window k = samples [k*60*fs, (k+1)*60*fs). Readings per window, matching the model's 4 inputs (src/live/live_engine.py):
  chest_hr          heart rate from the finger pulse signal (a stand-in for chest ECG heart rate; labeled)
  chest_hrv_rmssd   None: finger-pulse HRV is not trusted (WESAD wrist pulse gave implausible RMSSD); the value is logged as an extra
  wrist_eda_level   mean skin conductance in microsiemens over the window (1 / Seeed's resistance formula), None without a calibration reading
  wrist_eda_trend   least-squares slope of the per-second conductance, microsiemens per second
Provisional choices (ours, labeled): at least MIN_BEATS detected beats for a heart rate; no signal-quality gate yet (quality is not computed;
decide after looking at real signals); the channel used for the pulse (IR or red) is a parameter, to be decided on the real device.
"""
import numpy as np

SPS = 100
WINDOW_S = 60
MIN_BEATS = 5                         # provisional, ours


def gsr_resistance_ohm(reading12, cal10):
    """Seeed Grove GSR wiki formula: R = ((1024 + 2*x) * 10000) / (cal - x), written for a 0..1023 reading x.
    The board reads 12 bits, so x = reading / 4 (our rescaling to the formula's 10-bit scale). cal = the 10-bit reading with the sensor NOT worn
    after turning the potentiometer to its minimum (the wiki's calibration). Returns None when cal - x <= 0."""
    x = np.asarray(reading12, float) / 4.0
    denom = cal10 - x
    with np.errstate(divide="ignore", invalid="ignore"):
        r = ((1024.0 + 2.0 * x) * 10000.0) / denom
    return np.where(denom > 0, r, np.nan)


def conductance_uS(resistance_ohm):
    return 1e6 / np.asarray(resistance_ohm, float)


def sweat_features(gsr12_window, fs, cal10):
    """Mean skin conductance (microsiemens) over a 60 s window and its per-second least-squares slope (microsiemens per second).
    None, None without a calibration reading or with fewer than 10 usable seconds. Missing is never filled."""
    if cal10 is None:
        return None, None
    cond = conductance_uS(gsr_resistance_ohm(np.array(gsr12_window, float), cal10))
    per_s = np.nanmean(cond.reshape(WINDOW_S, fs), axis=1)                 # one value per second
    ok = np.isfinite(per_s)
    if ok.sum() < 10:
        return None, None
    return float(np.nanmean(per_s)), float(np.polyfit(np.arange(WINDOW_S)[ok], per_s[ok], 1)[0])


class StreamBuffer:
    def __init__(self, heart_fn, fs=SPS, channel="ir", gsr_cal10=None):
        self.heart_fn = heart_fn            # (signal, fs) -> (hr[], rmssd[], n_beats[]) per 60 s window, over the whole signal so far
        self.fs, self.channel, self.cal = fs, channel, gsr_cal10
        self.red, self.ir, self.gsr = [], [], []
        self.done = 0                       # windows already returned

    def add_sample(self, red, ir, gsr12):
        self.red.append(red); self.ir.append(ir); self.gsr.append(gsr12)

    def new_windows(self):
        """Return the readings of every window that has completed since the last call (a list of dicts)."""
        out = []
        n_done = len(self.ir) // (self.fs * WINDOW_S)
        while self.done < n_done:
            k = self.done
            sig = np.array(self.ir if self.channel == "ir" else self.red, float)[: (k + 1) * self.fs * WINDOW_S]
            hr, rmssd, nb = self.heart_fn(sig, self.fs)
            lo, hi = k * self.fs * WINDOW_S, (k + 1) * self.fs * WINDOW_S
            hr_k = float(hr[k]) if (k < len(hr) and np.isfinite(hr[k]) and nb[k] >= MIN_BEATS) else None
            level, trend = sweat_features(self.gsr[lo:hi], self.fs, self.cal)
            out.append({"chest_hr": hr_k, "chest_hrv_rmssd": None, "wrist_eda_level": level, "wrist_eda_trend": trend,
                        "extras": {"n_beats": int(nb[k]) if k < len(nb) else 0, "rmssd_untrusted": (float(rmssd[k]) if k < len(rmssd) and np.isfinite(rmssd[k]) else None)}})
            self.done += 1
        return out


ECG_SPS = 250
LEADOFF_LIMIT = 0.20       # a minute with more than 20% lead-off samples has no heart rate or RMSSD (Lakshita, 2026-11-07)
CLIP_LIMIT = 0.05          # a minute with more than 5% of samples pinned at 0 or 4095 has no heart rate or RMSSD (Lakshita approved 2026-11-14; starting value from one quick look, not tuned)
ADC_MAX = 4095


class EcgBuffer:
    """One-minute readings from the ECG stream (firmware/05_ecg_gsr_stream): samples (ecg12, lo, gsr12) at ECG_SPS per second.
    heart_fn(signal, fs) -> (hr[], rmssd[], n_beats[]) over the whole signal so far (src/live/ecg_features.py).
    hrv_mode 'missing' (default): the agent gets no HRV (the engine treats it as at baseline); 'feed': the ECG RMSSD is passed on, unvalidated.
    The RMSSD is always kept in extras. A window is valid for heart rate only if lead-off <= LEADOFF_LIMIT, pinned samples <= CLIP_LIMIT, and it has at least MIN_BEATS beats."""

    def __init__(self, heart_fn, fs=ECG_SPS, gsr_cal10=None, hrv_mode="missing"):
        self.heart_fn, self.fs, self.cal, self.hrv_mode = heart_fn, fs, gsr_cal10, hrv_mode
        self.ecg, self.lo, self.gsr = [], [], []
        self.done = 0

    def add_sample(self, ecg12, lo, gsr12):
        self.ecg.append(ecg12); self.lo.append(lo); self.gsr.append(gsr12)

    def seconds(self):
        return len(self.ecg) / self.fs

    def new_windows(self):
        out = []
        n_done = len(self.ecg) // (self.fs * WINDOW_S)
        while self.done < n_done:
            k = self.done
            lo_i, hi_i = k * self.fs * WINDOW_S, (k + 1) * self.fs * WINDOW_S
            leadoff = float(np.mean(np.array(self.lo[lo_i:hi_i]) != 0))
            seg = np.array(self.ecg[lo_i:hi_i])
            clipped = float(np.mean((seg <= 0) | (seg >= ADC_MAX)))
            clean = leadoff <= LEADOFF_LIMIT and clipped <= CLIP_LIMIT
            hr, rmssd, nb = self.heart_fn(np.array(self.ecg[:hi_i], float), self.fs)
            ok = clean and k < len(hr) and np.isfinite(hr[k]) and nb[k] >= MIN_BEATS
            hr_k = float(hr[k]) if ok else None
            rm_k = float(rmssd[k]) if (clean and k < len(rmssd) and np.isfinite(rmssd[k])) else None
            level, trend = sweat_features(self.gsr[lo_i:hi_i], self.fs, self.cal)
            out.append({"chest_hr": hr_k, "chest_hrv_rmssd": rm_k if self.hrv_mode == "feed" else None,
                        "wrist_eda_level": level, "wrist_eda_trend": trend,
                        "extras": {"n_beats": int(nb[k]) if k < len(nb) else 0, "rmssd_unvalidated": rm_k,
                                   "leadoff_share": round(leadoff, 4), "clipped_share": round(clipped, 4), "hr_valid": bool(ok)}})
            self.done += 1
        return out
