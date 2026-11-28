# First programs for the ESP32 (Arduino IDE)

Do them in order; each one needs the one before. All three are untested until you run them on the real parts.
1. `01_i2c_scan`: confirms the MAX30102 answers at 0x57.
2. `02_max30102_raw`: prints the raw pulse signal for the Serial Plotter.
3. `03_gsr_raw`: prints the raw sweat reading.
Set-up and wiring: `docs/hardware_datasheet_note.md`. Power from a power bank (not a laptop on its wall charger) when sensors touch skin.
Not a medical device.
4. `04_stream`: streams the pulse signal and sweat reading to the laptop app (`python3.10 src/live_app.py`, mode Live). Close the Serial Monitor first. Untested until run on the real parts.
5. `05_ecg_gsr_stream`: the sketch for the ECG sessions and mini-trials (ECG on A0, lead-off on D2 and D3, sweat on A1; 250 samples per second). Compiles for the Nano ESP32; untested on the real board until test B1. The older `04_stream` (finger pulse) is kept but not used.

