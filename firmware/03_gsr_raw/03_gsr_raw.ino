// Step 3: read the Grove GSR (sweat) sensor. (UNTESTED on the real board.)
// Wiring: GSR red wire -> 3V3, black -> GND, yellow (signal) -> A0. Do NOT use A4 or A5 (those are the I2C pins).
// Seeed's wiki: calibrate with the sensor NOT worn, turning the small potentiometer until the reading is at its minimum; then wear it
// on two fingers of one hand. The sensor measures resistance, not conductance.
// The Nano ESP32 datasheet does not state the ADC resolution, so we set it ourselves below; check that this call works on your board.
const int GSR_PIN = A0;

void setup() {
  Serial.begin(115200);
  while (!Serial && millis() < 3000) {}
  analogReadResolution(12);                 // 12-bit (0..4095); our explicit choice. Seeed's formula assumes 10-bit (0..1023).
  Serial.println("gsr_raw_12bit");
}

void loop() {
  long total = 0;
  for (int i = 0; i < 10; i++) { total += analogRead(GSR_PIN); delay(5); }   // same 10-reading average as Seeed's example
  Serial.println(total / 10);
  delay(100);
}
