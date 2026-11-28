// Step 2: print the raw red and infrared pulse signal so you can look at it in the Serial Plotter. (UNTESTED on the real board.)
// Needs the library "SparkFun MAX3010x Pulse and Proximity Sensor Library" (Arduino IDE: Tools > Manage Libraries).
// Wiring as in step 1. Settings are our starting choices and are all allowed by the MAX30102 datasheet:
//   400 samples per second, 118 us pulse width (16-bit), SpO2 mode (red + IR). The datasheet gives no minimum rate for HRV.
// Rest a fingertip lightly on the sensor, keep still, and open Tools > Serial Plotter at 115200 baud. You want a regular wave, one bump per beat.
#include <Wire.h>
#include "MAX30105.h"       // the SparkFun library's class name; it also drives the MAX30102

MAX30105 sensor;

void setup() {
  Serial.begin(115200);
  while (!Serial && millis() < 3000) {}
  Wire.begin();
  if (!sensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("MAX30102 not found: run step 1 first and check the wiring");
    while (true) delay(1000);
  }
  // setup(LED current code (0x3C is about 12 mA), samples averaged, LED mode 2 = red + IR, sample rate, pulse width, ADC range)
  sensor.setup(0x3C, 1, 2, 400, 118, 16384);
  Serial.println("red,ir");
}

void loop() {
  sensor.check();
  while (sensor.available()) {
    Serial.print(sensor.getFIFORed());
    Serial.print(",");
    Serial.println(sensor.getFIFOIR());
    sensor.nextSample();
  }
}
