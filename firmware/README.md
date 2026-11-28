# Firmware (Arduino Nano ESP32, Arduino IDE)

Back to the [main README](../README.md).

## The sketch used in the sessions

`05_ecg_gsr_stream`: streams the chest ECG to the laptop app at 250 samples per second, one line per sample: `E,seq,micros,ecg12,lo,gsr12` (sequence number, time, ECG reading, lead-off flag, sweat reading). Used for every live session and mini-trial.

Wiring (AD8232 ECG board):

| AD8232 | Nano ESP32 |
| --- | --- |
| OUTPUT | A0 |
| LO+ | D2 |
| LO− | D3 |
| 3.3V | 3.3V (never 5V) |
| GND | GND |

The sweat sensor (Grove GSR) was on A1; it failed its check and later broke, so the sessions ran on the heart signal only. Close the Arduino Serial Monitor before starting the app (`python3.10 src/live/live_app.py`), since only one program can hold the port.

## Earlier sketches (kept, not used in the sessions)

1. `01_i2c_scan`: checks that the MAX30102 finger-pulse sensor answers at 0x57.
2. `02_max30102_raw`: raw pulse signal for the Serial Plotter.
3. `03_gsr_raw`: raw sweat reading.
4. `04_stream`: the first streaming sketch (finger pulse and sweat), replaced by the ECG.

More on the parts: [`docs/hardware_datasheet_note.md`](../docs/hardware_datasheet_note.md).

**Safety:** electrodes on the body only with the laptop on battery, never on its wall charger. Not a medical device.
