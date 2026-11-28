# Wiring and settings note: MAX30102, Nano ESP32, Grove GSR (2026-10-28)

Read from the manufacturers' documents. "Not found" means I could not find it in the text I read, so check it before relying on it. Our own choices are labeled. Nothing here has been tested on the real parts yet.

Sources: **[MAX]** Maxim Integrated MAX30102 datasheet (a copy hosted by Chipsmall; the official Analog Devices page could not be reached) · **[NANO]** Arduino Nano ESP32 datasheet ABX00083, modified 21/10/2026 (docs.arduino.cc) · **[GSR]** Seeed Grove GSR wiki (wiki.seeedstudio.com/Grove-GSR_Sensor) · **[LIST]** the AITRIP Amazon listing for the breakout board.

## MAX30102 (optical pulse sensor, I2C)
- **Chip supplies [MAX]:** VDD 1.7 to 2.0 V (1.8 V typical); LED supply VLED+ 3.1 to 5.25 V (3.3 V typical). The breakout board's own regulator is what lets it run from the ESP32's 3.3 V: the listing says VIN takes 1.8 to 5 V [LIST]. **Not found:** the breakout's schematic, so I do not know how the board shifts the I2C levels.
- **I2C level [MAX]:** the chip's own inputs are relative to VDD (high level 0.7 x VDD). **The breakout has a pad that sets the I2C pull-up to 1.8 V or 3.3 V [LIST]: set it to 3.3 V for the ESP32** (the ESP32's pins are 3.3 V only, [NANO] Sec. 11.2). Confirm with the board's silkscreen before powering.
- **I2C address [MAX]:** write 0xAE, read 0xAF, so the 7-bit address is 0x57 (derived by shifting). Clock up to 400 kHz.
- **Modes [MAX], register 0x09:** Heart Rate mode = **Red LED only**; SpO2 mode = Red and IR; Multi-LED = Red and IR. **Open choice for the test:** many hobby libraries read the IR channel in SpO2 mode. The datasheet does not say which channel is better for pulse timing, so we try both and keep what gives the cleaner wave (our choice, to be decided on the real device).
- **Sample rate [MAX], register 0x0A (SPO2_SR):** 50, 100, 200, 400, 800, 1000, 1600 or 3200 samples per second. The pulse width sets an upper limit: 69 us gives 15-bit resolution, 118 us 16-bit, 215 us 17-bit, 411 us 18-bit. In **Heart Rate mode** (Table 12): all rates up to 400/s at every pulse width; 800/s and 1000/s at every width; 1600/s at 69, 118 and 215 us; 3200/s at 69 us only. Sample averaging (register 0x08) can combine 1, 2, 4, 8, 16 or 32 samples per output sample.
- **Minimum sample rate for HRV: not found.** No source I found gives one, so we choose from the table above and check the waveform on the real device (our choice).
- **LED current [MAX], registers 0x0C / 0x0D:** 0 to about 50 mA in steps of about 0.2 mA (typical; the datasheet warns the real current varies from part to part). Tune it so the waveform is not clipped.
- **FIFO [MAX]:** depth 32 samples, 3 bytes per channel per sample; reading FIFO_DATA (0x07) does not advance the register address automatically, so burst reads need care.
- **Power note [MAX]:** the LED supply needs very low resistance and at least 1 uF of bypass capacitance close to the chip, or LED ripple becomes noise in the signal. The breakout should have this; check the board.

## Arduino Nano ESP32 [NANO]
- **Module:** u-blox NORA-W106-10B (ESP32-S3). **Bluetooth LE v5.0**, and Wi-Fi.
- **Power:** operating voltage 3.3 V. **All digital and analog pins are 3.3 V; do not connect higher-voltage devices** (Sec. 11.2). There is **no 5 V pin**: 5 V exists only on VBUS when powered over USB-C, and not when powered by VIN (Sec. 11.4). VIN recommended 6 to 21 V. Do not power over USB-C with more than 5 V. The 3.3 V pin is meant to power external components (Sec. 11.5); **its maximum current: not found.**
- **I2C (Sec. 8.1):** default **A4 = SDA, A5 = SCL**, changeable to most GPIOs; many libraries assume A4/A5, so use them. Wire the MAX30102 to 3.3 V, GND, A4 and A5.
- **Analog pins (JP1 header, Sec. 12.1):** A0 to A7 are on the analog header. Note that A4 and A5 double as the I2C pins, so put the GSR signal on **A0, A1, A2 or A3**.
- **GPIO current:** up to 40 mA source and 28 mA sink per pin (Sec. 11.6).
- **ADC resolution and any ADC caveats: not found** in this datasheet (it only says "8x analog (available in RTC mode)"). Check Espressif's and Arduino's ESP32 documentation before trusting the sweat reading, and set the resolution explicitly in code.

## Grove GSR (sweat) [GSR]
- **Supply and output:** 3.3 V or 5 V; analog voltage output. It measures **resistance, not conductance** (the wiki's own warning). Wire colors given: black = GND, red = power, white = NC, **yellow = signal**.
- **Use:** two electrodes on two fingers of one hand; the finger contacts are nickel.
- **Calibration:** without wearing the sensor, turn the small potentiometer until the serial reading is at its minimum, then wear it.
- **Resistance formula [GSR]:** human resistance (ohms) = ((1024 + 2 x reading) x 10000) / (calibration reading - reading), written for a 0 to 1023 (10-bit) reading. **Not found:** how to adapt it to a 3.3 V board with a different ADC resolution. We only use sweat relative to the session baseline, so a fixed rescaling to the formula's 10-bit scale is enough; set and document it (our choice).
- **Conversion we need:** the model trained on WESAD's electrodermal activity, which is conductance (microsiemens). We take 1 / resistance and use it relative to the baseline (our choice, labeled).
- **Safety notes for the sensor: not found.**

## Before wiring day (checklist)
1. Identify the pull-up pad on the MAX30102 board and set it to 3.3 V.
2. Wire MAX30102 to 3.3 V, GND, A4 (SDA), A5 (SCL). Wire the GSR to 3.3 V, GND and A0.
3. Power the ESP32 from a power bank, not from a laptop that is on its charger, while any sensor touches skin (our precaution; the sources I read only cover the ECG board for this).
4. First check: read the MAX30102's I2C address (should answer at 0x57).
5. Then the raw waveform: plot it, count the beats against a manual pulse count.

## Wiring as built (handoff of 2026-11-07; supersedes the MAX30102 wiring above for the ECG sessions)
| From | To |
|---|---|
| Nano 3V3 | + rail |
| Nano GND (unlabeled pin between RST and D2) | - rail |
| AD8232 GND / 3.3V | - rail / + rail (3.3 V only, never 5 V) |
| AD8232 OUTPUT | A0 |
| AD8232 LO- / LO+ | D2 / D3 |
| Grove GSR black / red | - rail / + rail |
| Grove GSR yellow (signal) | A1 |
The MAX30102 is unused. Keep wires out of the RST column (a wire there can reset the board). A0 to A3 are on ADC1, which keeps working with Wi-Fi and Bluetooth on. Firmware: `firmware/05_ecg_gsr_stream` (compiled against the Espressif ESP32 core 3.3.12, board `esp32:esp32:nano_nora`, with the Arduino IDE's bundled command-line tool; not yet run on the board).

