"""Make the 5-minute audio for calming audio, PMR and guided meditation (2026-11-25; Lakshita asked for all actions to have audio).

Labels (state them wherever these are used):
- PMR and guided meditation: spoken by the macOS `say` voice from scripts written here (standard tense-and-release PMR steps;
  focused-attention meditation on breath, body and a repeated word, the type used in S20). 5 minutes, NOT the studied
  20-minute protocols (S14, S20); the simulator already labels these effects as extrapolated to 5 minutes.
- Calming audio: SYNTHETIC slow wave-like noise, NOT the nature recording studied in S06/S07.
- Haptic pulse has no audio version (it is a vibration on the skin; no wristband), so it stays blocked.
All files: 300.0 s, 22,050 Hz, mono, 16-bit, like the two locked files.
Usage (project root):  .venv/bin/python -I src/live/make_audio_extra.py
"""
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SR, DUR = 22050, 300.0
P = lambda s: f"[[slnc {int(s * 1000)}]]"

PMR = [("Progressive muscle relaxation. Sit comfortably and let your eyes close if you like.", 4),
       ("You will tense each group of muscles for about five seconds, then let go and notice the difference.", 4)]
for group, how in [("hands", "Make tight fists with both hands"), ("arms", "Bend your elbows and tense your upper arms"),
                   ("shoulders", "Raise your shoulders up toward your ears"), ("face", "Scrunch up your face: eyes, forehead and jaw"),
                   ("stomach", "Tighten your stomach muscles"), ("legs", "Press your feet into the floor and tense your thighs"),
                   ("feet", "Curl your toes downward")]:
    PMR += [(f"{how}. Hold.", 5), (f"And release. Let your {group} go loose and heavy. Notice the difference.", 18)]
PMR += [("Now let your whole body stay loose. Breathe slowly and rest.", 20)]

MED = [("Guided meditation. Sit comfortably. Let your eyes close or rest your gaze on the floor.", 5),
       ("Bring your attention to your breath. Notice the air coming in, and going out.", 20),
       ("If your mind wanders, that is fine. Gently bring it back to the breath.", 25),
       ("Now notice your body. Your feet on the floor. Your hands resting. Your shoulders.", 20),
       ("Let any tension soften as you breathe out.", 25),
       ("Now, with each breath out, silently say the word: calm.", 25),
       ("Breathing in. Breathing out. Calm.", 30),
       ("Keep resting your attention on the breath and the word.", 30),
       ("Gently let the word go, and simply breathe.", 25),
       ("Slowly bring your attention back to the room. When you are ready, open your eyes.", 5)]


# Chanting (2026-11-27, Lakshita asked; pilot only, NOT an agent action: humming/chanting has no cited effect in the simulator).
# Spoken cues only; she chants "Om" herself.
CHANT = [("Chanting. Sit comfortably. Breathe in through your nose, and on the out breath, chant: Om.", 20)]
CHANT += [("Breathe in. And chant: Om.", 21)] * 10
CHANT += [("Let the chant go. Sit quietly and breathe.", 5)]


def speak(script, out):
    text = " ".join(t + " " + P(s) for t, s in script)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d) / "x.wav"
        subprocess.run(["say", "-r", "150", "-o", str(tmp), f"--data-format=LEI16@{SR}", text], check=True)
        with wave.open(str(tmp)) as w:
            a = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    write(fit(a), out)


def fit(a):
    n = int(SR * DUR)
    if len(a) > n:
        raise SystemExit(f"script runs {len(a) / SR:.0f} s, longer than {DUR:.0f} s: shorten it")
    return np.concatenate([a, np.zeros(n - len(a), np.int16)])


def calming():
    rng = np.random.default_rng(0)
    n = int(SR * DUR)
    brown = np.cumsum(rng.standard_normal(n))
    brown -= np.convolve(brown, np.ones(SR) / SR, mode="same")          # remove slow drift
    t = np.arange(n) / SR
    swell = 0.55 + 0.45 * np.sin(2 * np.pi * t / 9.0) ** 2               # slow 9-second wave-like swell
    x = brown * swell
    ramp = np.minimum(1, np.minimum(t, DUR - t) / 5.0)                   # 5 s fade in and out
    x = x * ramp / np.abs(x).max() * 0.35 * 32767
    return x.astype(np.int16)


def write(a, out):
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(a.tobytes())
    print(f"{out.name}: {len(a) / SR:.1f} s, peak {int(np.abs(a).max())}")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["chant"]:                 # only the chanting file (leaves the locked files untouched)
        speak(CHANT, ROOT / "audio" / "chant_om_5min.wav")
        raise SystemExit
    speak(PMR, ROOT / "audio" / "pmr_spoken_5min.wav")
    speak(MED, ROOT / "audio" / "guided_meditation_spoken_5min.wav")
    write(calming(), ROOT / "audio" / "calming_audio_synthetic_5min.wav")
