// Step 5: stream the ECG (AD8232), its lead-off flags and the sweat sensor (Grove GSR) to the laptop app. (UNTESTED on the real board.)
// Pins from the handoff of 2026-11-07:  ECG OUTPUT -> A0, LO- -> D2, LO+ -> D3, GSR signal (yellow) -> A1.
// AD8232 power: 3.3 V only, never 5 V. GSR: red -> 3V3, black -> GND. Keep wires out of the RST column.
// Close the Serial Monitor before running the app: only one program can use the port at a time.
// Line format (one per sample, 250 per second):  E,<seq>,<micros>,<ecg 12-bit>,<lo>,<gsr 12-bit>
//   seq    counts up by 1 per line, so the laptop can see lost lines
//   micros the time the sample was taken (from the board's clock)
//   lo     2 bits: 2 = LO- (D2) high, 1 = LO+ (D3) high; 0 = both electrodes attached, 3 = both off
//   gsr    read every 25th sample (10 per second) as the average of 8 readings; the last value is repeated in between
// Timing: an absolute schedule on micros() (next slot = previous slot + 4000 us), so a slow loop does not drift; the app and test B2 measure how well it holds.
const int ECG_PIN = A0, GSR_PIN = A1;
const int LO_MINUS = D2, LO_PLUS = D3;
const unsigned long PERIOD_US = 4000;       // 250 samples per second (decision of 2026-11-07, see docs/test_design.md section 10)
unsigned long nextSlot;
unsigned long seq = 0;
int gsrHeld = 0;

void setup() {
  Serial.begin(115200);
  while (!Serial && millis() < 3000) {}
  analogReadResolution(12);                  // our explicit choice; the Arduino datasheet does not state the default
  pinMode(LO_MINUS, INPUT);
  pinMode(LO_PLUS, INPUT);
  Serial.println("# stream v2 sps=250 cols=E,seq,micros,ecg12,lo,gsr12 pins=A0,D2,D3,A1");
  nextSlot = micros() + PERIOD_US;
}

void loop() {
  while ((long)(micros() - nextSlot) < 0) {}   // wait for the slot
  unsigned long t = micros();
  nextSlot += PERIOD_US;
  int ecg = analogRead(ECG_PIN);
  int lo = (digitalRead(LO_MINUS) << 1) | digitalRead(LO_PLUS);
  if (seq % 25 == 0) {
    long g = 0;
    for (int i = 0; i < 8; i++) g += analogRead(GSR_PIN);
    gsrHeld = g / 8;
  }
  Serial.printf("E,%lu,%lu,%d,%d,%d\n", seq, t, ecg, lo, gsrHeld);
  seq++;
}
