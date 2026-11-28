// TrembleMAIN: two motors, two buttons
const int MOTOR_WRIST  = D0;
const int MOTOR_HAND   = D2;
const int BTN_STRENGTH = D4;
const int BTN_SITE     = D6;

const int LEVELS[4] = {0, 102, 179, 255};   // Off, Low 40%, Medium 70%, High 100%
const char* LEVEL_NAMES[4] = {"Off", "Low", "Medium", "High"};
const char* SITE_NAMES[3]  = {"Wrist", "Hand", "Both"};

int  level  = 0;     // starts Off
int  site   = 2;     // 0 wrist, 1 hand, 2 both
bool pulsed = true;  // false = steady

const unsigned long PULSE_PERIOD_MS = 125;                 // about 8 bursts per second
const unsigned long AUTO_OFF_MS     = 10UL * 60UL * 1000UL; // 10 minutes
const unsigned long LONG_PRESS_MS   = 600;

unsigned long lastActivity = 0;
bool strengthPrev = HIGH, sitePrev = HIGH;
unsigned long strengthPressAt = 0, siteDownAt = 0;
bool siteLongDone = false;

void printStatus() {
  Serial.print("Strength: "); Serial.print(LEVEL_NAMES[level]);
  Serial.print(" | Site: ");  Serial.print(SITE_NAMES[site]);
  Serial.print(" | Mode: ");  Serial.println(pulsed ? "Pulsed" : "Steady");
}

void setup() {
  Serial.begin(115200);
  pinMode(MOTOR_WRIST, OUTPUT);
  pinMode(MOTOR_HAND, OUTPUT);
  pinMode(BTN_STRENGTH, INPUT_PULLUP);
  pinMode(BTN_SITE, INPUT_PULLUP);
  lastActivity = millis();
  printStatus();
}

void loop() {
  unsigned long now = millis();

  // Button 1: each press steps Off -> Low -> Medium -> High -> Off
  bool s = digitalRead(BTN_STRENGTH);
  if (s == LOW && strengthPrev == HIGH && now - strengthPressAt > 40) {
    level = (level + 1) % 4;
    strengthPressAt = now;
    lastActivity = now;
    printStatus();
  }
  strengthPrev = s;

  // Button 2: short press = wrist/hand/both, long press = steady/pulsed
  bool t = digitalRead(BTN_SITE);
  if (t == LOW && sitePrev == HIGH) { siteDownAt = now; siteLongDone = false; }
  if (t == LOW && !siteLongDone && now - siteDownAt >= LONG_PRESS_MS) {
    pulsed = !pulsed;
    siteLongDone = true;
    lastActivity = now;
    printStatus();
  }
  if (t == HIGH && sitePrev == LOW && !siteLongDone && now - siteDownAt > 40) {
    site = (site + 1) % 3;
    lastActivity = now;
    printStatus();
  }
  sitePrev = t;

  // Auto-off after 10 minutes with no button press
  if (level > 0 && now - lastActivity > AUTO_OFF_MS) {
    level = 0;
    printStatus();
  }

  // Drive the motors
  bool on = true;
  if (pulsed) on = (now % PULSE_PERIOD_MS) < (PULSE_PERIOD_MS / 2);
  int duty = (level > 0 && on) ? LEVELS[level] : 0;
  analogWrite(MOTOR_WRIST, (site == 0 || site == 2) ? duty : 0);
  analogWrite(MOTOR_HAND,  (site == 1 || site == 2) ? duty : 0);
}