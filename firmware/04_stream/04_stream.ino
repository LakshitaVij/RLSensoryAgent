// Step 4: stream the pulse signal and the sweat reading to the laptop app. (UNTESTED on the real board: first run is the test.)
// Wiring: as steps 1 to 3 (MAX30102: 3V3, GND, A4 = SDA, A5 = SCL; sweat sensor: red = 3V3, black = GND, yellow = A0).
// Close the Serial Monitor before running the app: only one program can use the port at a time.
// Output: one line per sample:  S,<millis>,<red>,<ir>,<gsr 12-bit>
// MAX30102 settings (datasheet Table 3 and Table 12 allow them): 400 samples/s internally, 4 averaged per output sample = 100 samples/s, 118 us pulse width (16-bit).
#include <Wire.h>
#include "MAX30105.h"

MAX30105 sensor;
const int GSR_PIN = A0;

void setup() {
  Serial.begin(115200);
  while (!Serial && millis() < 3000) {}
  analogReadResolution(12);               // our explicit choice; the Arduino datasheet does not state the default
  Wire.begin();
  if (!sensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("# ERROR MAX30102 not found");
    while (true) delay(1000);
  }
  sensor.setup(0x3C, 4, 2, 400, 118, 16384);   // LED current 0x3C (about 12 mA), 4 averaged, red + IR, 400/s, 118 us, ADC range 16384 nA
  Serial.println("# stream v1 sps=100 cols=S,millis,red,ir,gsr12");
}

void loop() {
  sensor.check();
  while (sensor.available()) {
    uint32_t red = sensor.getFIFORed();
    uint32_t ir = sensor.getFIFOIR();
    long g = 0;
    for (int i = 0; i < 8; i++) g += analogRead(GSR_PIN);     // average 8 readings to calm ADC noise
    Serial.printf("S,%lu,%lu,%lu,%ld\n", (unsigned long)millis(), (unsigned long)red, (unsigned long)ir, g / 8);
    sensor.nextSample();
  }
}
