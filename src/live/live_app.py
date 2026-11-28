"""Version 2 session app: a LOCAL web page for running a session (nothing is sent anywhere; the server only listens on 127.0.0.1).

Run (project root):   python3.10 src/live/live_app.py        then open  http://127.0.0.1:8765
Modes: replay (a recorded DEVELOPMENT person fed through the same engine; held-out people are never available),
       test (you type each window's readings yourself), live (the ESP32 streams the sensors over USB; ECG firmware/05_ecg_gsr_stream, or the older finger pulse 04_stream),
       minitrial (no agent: coin-flipped audio versus quiet after a mild stress task; docs/test_design.md section G). Live and minitrial are UNTESTED on real hardware.
Session design: docs/session_protocol.md. Decision logic: src/live/live_engine.py. Logs: logs/session_*.jsonl (local only, git-ignored).
This is not a medical device and not medical advice. The STOP button always ends the session at once.
"""
import hashlib
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = sorted(str(d) for d in (ROOT / "src").iterdir() if d.is_dir() and not d.name.startswith("_"))
sys.path.insert(0, str(ROOT))
import live_engine as le
import live_sensor
import minitrial
from env import usable_subjects

HOST, PORT = "127.0.0.1", 8765
MODEL = ROOT / "models" / "final_4reading_seed42.pt"
AUDIO = {"paced_breathing": "paced_breathing_4in_6out.wav", "physiological_sigh": "physiological_sigh.wav",
         "calming_audio": "calming_audio_synthetic_5min.wav", "pmr": "pmr_spoken_5min.wav", "guided_meditation": "guided_meditation_spoken_5min.wav",
         "chanting": "chant_om_5min.wav"}   # src/live/make_audio_extra.py (labels there)
CUES = {"stress_start": "stress_start.wav", "stress_stop": "stress_stop.wav"}     # spoken instructions, not interventions
SESSION_WINDOWS = le.BASELINE_WINDOWS + 40
REPLAY_SECONDS_PER_WINDOW = 0.4
CHECKS_BASE = ("off_charger", "no_caffeine_exercise", "feel_well")
CHECKS_ECG = CHECKS_BASE + ("pads_taped", "leadoff_clear", "gsr_calibrated")      # start-of-session checklist (docs/test_design.md section E)
import os
SCHEDULE_FILE = Path(os.environ.get("MINITRIAL_SCHEDULE") or (ROOT / "logs" / "minitrial_schedule.json"))   # env var: a separate schedule (e.g. the one-trial-per-exercise pilot)
LOCK = threading.Lock()
S = {"status": "idle"}
POLICY = None


def policy_fn(choice="top", seed=None, record=None):
    import policy_choice                                         # needs torch (run with python3.10)
    return policy_choice.make_policy(MODEL, le.FEATURES, choice, seed, record)


def log(event, **kw):
    if S.get("logfile"):
        with open(S["logfile"], "a") as f:
            f.write(json.dumps({"t": round(time.time(), 3), "event": event, **kw}) + "\n")


def reset_session(mode, pattern, practice, subject, checklist, with_engine=True, choice="top"):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (ROOT / "logs").mkdir(exist_ok=True)
    seed, probrec = int(time.time()), {}
    S.clear()
    S.update(status="running", mode=mode, pattern=pattern, practice=practice, subject=subject, started=time.time(),
             engine=le.Engine(policy_fn(choice, seed, probrec)) if with_engine else None, choice=choice, seed=seed, probrec=probrec, points=[], decisions=[], play=None, play_id=0, ratings=[], stop=False,
             logfile=str(ROOT / "logs" / f"session_{stamp}_{mode}.jsonl"), message="", last_extras=None, reader=None, trial=None, schedule=None, last_trial=None,
             cue=None, cue_id=0)
    model_sha = hashlib.sha256(MODEL.read_bytes()).hexdigest() if MODEL.exists() else None
    log("meta", mode=mode, pattern=pattern, practice=practice, subject=subject, checklist=checklist, model=str(MODEL.name),
        model_sha256=model_sha, features=le.FEATURES, deliverable=sorted(le.DELIVERABLE),
        choice=choice, choice_seed=seed, note="actions without audio are blocked at runtime; not medical advice")


def feed_window(values):
    """Add one completed one-minute window of readings and make any decision that is due. Caller holds LOCK."""
    eng = S["engine"]
    eng.add_window(values)
    minute = len(eng.windows) - 1
    z = eng.z(eng.windows[-1]) if len(eng.windows) >= le.BASELINE_WINDOWS else [None] * len(le.FEATURES)
    pat = S["pattern"]
    block = le.block_at(pat, minute) if pat else "calm"
    point = {"minute": minute, "values": {k: (None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 5))
                                          for k, v in zip(le.FEATURES, eng.windows[-1])},
             "z": [None if (x is None or np.isnan(x)) else round(float(x), 3) for x in z], "block": block}
    S["points"].append(point)
    log("window", **point)
    # this window closes minute `minute`, so the cue is for the block that starts now (minute + 1)
    nxt = le.block_at(pat, minute + 1) if pat else "calm"
    kind = "stress_start" if nxt == "stress" and block != "stress" else "stress_stop" if block == "stress" and nxt != "stress" else None
    if kind and (ROOT / "audio" / CUES[kind]).exists():
        S["cue_id"] += 1
        S["cue"] = {"id": S["cue_id"], "file": CUES[kind], "kind": kind, "minute": minute + 1}
        log("cue", **S["cue"])
    while eng.can_decide() and eng.minute <= SESSION_WINDOWS - le.STEP_MIN:
        rec = eng.decide()
        rec["probs"] = S["probrec"].get("probs")
        rec["block"] = le.block_at(pat, rec["minute"]) if pat else "calm"
        S["decisions"].append(rec)
        log("decision", **rec)
        if rec["started"]:
            fname = AUDIO.get(rec["action"])
            if fname and (ROOT / "audio" / fname).exists():
                S["play_id"] += 1
                S["play"] = {"id": S["play_id"], "file": fname, "preview": S["mode"] == "replay", "action": rec["action"], "minute": rec["minute"]}
                log("audio", **S["play"])
            else:
                S["message"] = f"audio file for {rec['action']} is missing; nothing played"
                log("audio_missing", action=rec["action"])
    if len(eng.windows) >= SESSION_WINDOWS:
        S["status"] = "finished"
        log("finished")


def start_live(port, cal, sensor="ecg", hrv_mode="missing"):
    raw = ROOT / "logs" / ("raw_" + Path(S["logfile"]).stem[len("session_"):] + ".csv")
    log("live_start", port=port, gsr_cal10=cal, raw_file=raw.name, sensor=sensor, hrv_mode=hrv_mode,
        note=("chest-style ECG heart rate; HRV is %s (unvalidated)" % ("fed to the agent" if hrv_mode == "feed" else "not fed to the agent")) if sensor == "ecg"
        else "finger pulse stands in for chest heart rate; HRV not used")
    if cal is None:
        S["message"] = "No sweat calibration given: the sweat readings stay missing (treated as at baseline)."

    def on_window(win):
        with LOCK:
            if S.get("status") == "running":
                S["last_extras"] = win["extras"]
                log("window_extras", **win["extras"])
                feed_window({k: win[k] for k in le.FEATURES})

    def on_note(text):
        with LOCK:
            S["message"] = text
            log("note", text=text)

    stop = lambda: S.get("stop") or S.get("status") != "running"
    if sensor == "ecg":
        S["reader"] = live_sensor.EcgReader(live_sensor.serial_lines(port), on_window, on_note, stop, raw, gsr_cal10=cal, hrv_mode=hrv_mode)
    else:
        S["reader"] = live_sensor.Reader(live_sensor.serial_lines(port), on_window, on_note, stop, raw, gsr_cal10=cal)
    S["reader"].start()


def start_minitrial(port, cal):
    """Mini-trial mode: reads the ECG stream; trials are started one at a time from the page; the arms come from the stored schedule."""
    raw = ROOT / "logs" / ("raw_" + Path(S["logfile"]).stem[len("session_"):] + ".csv")
    S["schedule"] = minitrial.Schedule.load_or_create(SCHEDULE_FILE)
    log("minitrial_start", port=port, gsr_cal10=cal, raw_file=raw.name, schedule_file=SCHEDULE_FILE.name, schedule_seed=S["schedule"].data["seed"], counts=S["schedule"].counts())
    if cal is None:
        S["message"] = "No sweat calibration given: sweat stays missing (heart rate is the main outcome anyway)."

    def on_window(win):
        with LOCK:
            if S.get("status") != "running":
                return
            S["last_extras"] = win["extras"]
            t = S.get("trial")
            if not t:
                S["reader"].reset_buffer()                      # between trials nothing is kept
                return
            t["hr"].append(win["chest_hr"])
            t["eda"].append(win["wrist_eda_level"])
            log("trial_window", n=t["n"], index=len(t["hr"]) - 1, hr=win["chest_hr"], eda=win["wrist_eda_level"], **win["extras"])
            k = len(t["hr"])
            if k == minitrial.ARM_START_MIN and t["arm"] != "quiet":
                fname = AUDIO.get(t["arm"])
                if fname and (ROOT / "audio" / fname).exists():
                    S["play_id"] += 1
                    S["play"] = {"id": S["play_id"], "file": fname, "preview": False, "action": t["arm"], "minute": k}
                    log("audio", **S["play"], trial=t["n"])
                else:
                    t["audio_missing"] = True
                    S["message"] = f"audio file for {t['arm']} is missing; nothing played"
                    log("audio_missing", action=t["arm"], trial=t["n"])
            if k >= minitrial.TRIAL_MIN:
                finish_trial()

    def on_note(text):
        with LOCK:
            S["message"] = text
            log("note", text=text)

    S["reader"] = live_sensor.EcgReader(live_sensor.serial_lines(port), on_window, on_note, lambda: S.get("stop") or S.get("status") != "running",
                                        raw, gsr_cal10=cal)
    S["reader"].start()


def begin_trial():
    """Caller holds LOCK. Takes the next pending trial from the stored schedule and starts its clock at a fresh window buffer."""
    t = S["schedule"].next_pending()
    if t is None:
        return None
    S["reader"].reset_buffer()
    S["trial"] = {"n": t["n"], "arm": t["arm"], "hr": [], "eda": [], "started": time.time(), "audio_missing": False}
    log("trial_start", n=t["n"], arm=t["arm"], seq_at_start=S["reader"].last_seq, replacement_for=t["replacement_for"])
    return S["trial"]


def finish_trial(reason=None):
    """Caller holds LOCK. Scores the trial (valid only if the 3 baseline and 3 outcome windows have a heart rate) and updates the schedule."""
    t = S["trial"]
    out = minitrial.trial_outcomes(t["hr"], t["eda"]) if reason is None else None
    if reason is None and t["audio_missing"] and t["arm"] != "quiet":
        out, reason = None, "audio file missing"
    if out is None and reason is None:
        reason = "no valid heart rate in a baseline or outcome minute"
    S["schedule"].mark(t["n"], "valid" if out else "invalid", reason)
    log("trial_end", n=t["n"], arm=t["arm"], valid=bool(out), reason=reason, outcomes=out)
    S["last_trial"] = {"n": t["n"], "arm_hidden_until_done": True, "valid": bool(out), "reason": reason}
    S["trial"] = None


def replay_thread(subject):
    f = pd.read_csv(ROOT / "data" / "features" / f"{subject}_features.csv")
    for i in range(min(SESSION_WINDOWS, len(f))):
        time.sleep(REPLAY_SECONDS_PER_WINDOW)
        with LOCK:
            if S.get("stop") or S.get("status") != "running":
                return
            feed_window({k: float(f[f"raw_{k}"].iloc[i]) for k in le.FEATURES})


def minitrial_state():
    t = S.get("trial")
    sched = S["schedule"]
    base = {"status": S["status"], "mode": "minitrial", "message": S["message"], "play": S["play"], "last_extras": S["last_extras"],
            "counts": sched.counts() if sched else None, "last_trial": S["last_trial"], "windows": 0}
    if t:
        secs = S["reader"].buf.seconds() if S["reader"] else 0.0
        phase, left = minitrial.phase_at(secs)
        base.update(trial={"n": t["n"], "arm": t["arm"], "elapsed_s": round(secs), "phase": phase, "phase_left_s": round(left), "windows": len(t["hr"])})
    else:
        base["trial"] = None
    return base


def state_json():
    with LOCK:
        if S["status"] != "idle" and S.get("mode") == "minitrial":
            return minitrial_state()
        if S["status"] == "idle":
            return {"status": "idle", "audio_present": {k: (ROOT / "audio" / v).exists() for k, v in AUDIO.items()}, "model_present": MODEL.exists()}
        eng = S["engine"]
        n = len(eng.windows)
        return {"status": S["status"], "mode": S["mode"], "pattern": S["pattern"], "practice": S["practice"], "subject": S["subject"],
                "windows": n, "block": le.block_at(S["pattern"], n) if S["pattern"] else "calm",
                "next_decision_minute": eng.minute, "lock_left": eng.lock_left(), "actions_last_hour": eng.actions_last_hour(),
                "allowed": [a for a, ok in zip(le.ACTIONS, eng.mask()) if ok], "points": S["points"][-130:], "decisions": S["decisions"],
                "play": S["play"], "cue": S.get("cue"), "message": S["message"], "ratings": S["ratings"], "last_extras": S["last_extras"],
                "ratings_due": [m for m in (20, 40, 60) if n >= m and m not in [r["at_minute"] for r in S["ratings"]]],
                "plan": [(k, l) for k, l in le.PATTERNS[S["pattern"]]] if S["pattern"] else []}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self.send(200, (ROOT / "app" / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/state":
            return self.send(200, state_json())
        if path == "/api/ports":
            return self.send(200, live_sensor.list_ports())
        if path == "/api/subjects":
            u = usable_subjects()
            return self.send(200, u["train"] + u["validation"])                  # development people only
        if path.startswith("/audio/"):
            name = path[len("/audio/"):]
            if (name in AUDIO.values() or name in CUES.values()) and (ROOT / "audio" / name).exists():
                return self.send(200, (ROOT / "audio" / name).read_bytes(), "audio/wav")
        return self.send(404, {"error": "not found"})

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)) or b"{}")
        except Exception:
            return self.send(400, {"error": "bad json"})
        path = self.path.split("?")[0]
        with LOCK:
            if path == "/api/start":
                if S.get("status") == "running":
                    return self.send(409, {"error": "a session is already running"})
                mode = body.get("mode")
                pattern = int(body["pattern"]) if body.get("pattern") else None
                if mode not in ("replay", "test", "live", "minitrial") or (pattern is not None and pattern not in le.PATTERNS):
                    return self.send(400, {"error": "unsupported mode or pattern"})
                subject = body.get("subject")
                dev = usable_subjects(); dev = dev["train"] + dev["validation"]
                if mode == "replay" and subject not in dev:
                    return self.send(400, {"error": "replay only accepts development people"})
                checklist = body.get("checklist") or {}
                sensor = body.get("sensor", "ecg")
                ecg_mode = mode == "minitrial" or (mode == "live" and sensor == "ecg")
                need = CHECKS_ECG if ecg_mode else CHECKS_BASE
                if body.get("gsr_cal10") in (None, ""):
                    need = tuple(k for k in need if k != "gsr_calibrated")      # sweat sensor not used: nothing to calibrate
                if mode in ("test", "live", "minitrial") and not all(checklist.get(k) for k in need):
                    return self.send(400, {"error": "tick every check first"})
                hrv_mode = body.get("hrv_mode", "missing")
                if hrv_mode not in ("missing", "feed") or sensor not in ("ecg", "ppg"):
                    return self.send(400, {"error": "unsupported sensor or HRV mode"})
                port, cal = body.get("port"), body.get("gsr_cal10")
                if mode in ("live", "minitrial"):
                    if port not in live_sensor.list_ports():
                        return self.send(400, {"error": "pick the board's port from the list (plug the board in; close the Arduino Serial Monitor first)"})
                    try:
                        cal = float(cal) if cal not in (None, "") else None
                    except ValueError:
                        return self.send(400, {"error": "sweat calibration must be a number or empty"})
                if mode != "minitrial" and not MODEL.exists():
                    return self.send(500, {"error": f"model file missing: {MODEL.name}"})
                choice = body.get("choice", "top")
                if choice not in ("top", "sample"):
                    return self.send(400, {"error": "unsupported choice mode"})
                reset_session(mode, pattern, bool(body.get("practice")), subject, checklist, with_engine=(mode != "minitrial"), choice=choice)
                if mode == "live":
                    start_live(port, cal, sensor, hrv_mode)
                if mode == "minitrial":
                    start_minitrial(port, cal)
                if mode == "replay":
                    threading.Thread(target=replay_thread, args=(subject,), daemon=True).start()
                return self.send(200, {"ok": True})
            if S.get("status") not in ("running", "finished", "stopped"):
                return self.send(409, {"error": "no session"})
            if path == "/api/stop":
                S["stop"] = True
                if S["status"] == "running":
                    if S.get("trial"):
                        finish_trial("stopped by user")
                    S["status"] = "stopped"
                    log("stopped_by_user", windows=len(S["engine"].windows) if S["engine"] else None)
                return self.send(200, {"ok": True})
            if path == "/api/trial/start" and S.get("mode") == "minitrial" and S["status"] == "running":
                if S.get("trial"):
                    return self.send(409, {"error": "a trial is already running"})
                t = begin_trial()
                return self.send(200, {"ok": True, "n": t["n"]}) if t else self.send(409, {"error": "no pending trials left"})
            if path == "/api/window" and S["mode"] == "test" and S["status"] == "running":
                vals = {k: (None if body.get("values", {}).get(k) in (None, "") else float(body["values"][k])) for k in le.FEATURES}
                for _ in range(max(1, min(int(body.get("repeat", 1)), 60))):
                    if S["status"] == "running":
                        feed_window(vals)
                return self.send(200, {"ok": True})
            if path == "/api/block":
                log("manual_block_mark", kind=body.get("kind"), windows=len(S["engine"].windows) if S["engine"] else None)
                return self.send(200, {"ok": True})
            if path == "/api/rating":
                r = {"at_minute": int(body["at_minute"]), "arousal": int(body["arousal"]), "valence": int(body["valence"])}
                S["ratings"].append(r)
                log("rating", **r)
                return self.send(200, {"ok": True})
        return self.send(404, {"error": "not found"})


if __name__ == "__main__":
    print(f"Session app on http://{HOST}:{PORT}  (local only). Ctrl+C to quit.")
    print("Logs go to logs/ on this laptop only. Not a medical device. STOP ends a session at once.")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
