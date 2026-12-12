/*
 * Mega 1 — LOCAL INDICATOR STATION
 * ---------------------------------------------------------------
 * Alzheimer's disease staging research prototype. Not a medical device.
 * Connected to the PC over USB. The Python server sends one line
 * per prediction:
 *
 *      STAGE:MCI;CONF:0.71\n
 *
 * This board shows the result physically:
 *   - GREEN  LED  = CN  (cognitively normal)
 *   - AMBER  LED  = MCI (mild cognitive impairment)
 *   - RED    LED  = AD  (Alzheimer's disease)
 *   - BUZZER      = CN short chirp, MCI two beeps, AD long tone
 *   - 16x2 LCD    = stage + confidence
 *
 * WIRING (Arduino Mega 2560)
 *   GREEN  LED  -> D8   (+220R to LED, LED to GND)
 *   AMBER  LED  -> D9   (+220R)
 *   RED    LED  -> D10  (+220R)
 *   BUZZER      -> D11  (active buzzer to GND)
 *   I2C LCD     -> SDA=D20, SCL=D21, VCC=5V, GND=GND  (addr 0x27)
 *
 * LIBRARY: "LiquidCrystal I2C" by Frank de Brabander (Library Manager).
 *          If you use a parallel LCD instead, see the note at the bottom.
 * Set the Serial Monitor / server baud to 115200.
 */
#include <Wire.h>
#include <LiquidCrystal_I2C.h>

LiquidCrystal_I2C lcd(0x27, 16, 2);   // change 0x27 to 0x3F if your LCD is blank

const int PIN_GREEN = 8;
const int PIN_AMBER = 9;
const int PIN_RED   = 10;
const int PIN_BUZZ  = 11;

String buf = "";

void setLEDs(bool g, bool a, bool r) {
  digitalWrite(PIN_GREEN, g);
  digitalWrite(PIN_AMBER, a);
  digitalWrite(PIN_RED,   r);
}

void beep(int ms) { digitalWrite(PIN_BUZZ, HIGH); delay(ms); digitalWrite(PIN_BUZZ, LOW); }

void setup() {
  pinMode(PIN_GREEN, OUTPUT); pinMode(PIN_AMBER, OUTPUT);
  pinMode(PIN_RED, OUTPUT);   pinMode(PIN_BUZZ, OUTPUT);
  setLEDs(false, false, false);
  Serial.begin(115200);
  lcd.init(); lcd.backlight();
  lcd.setCursor(0, 0); lcd.print("AD Staging");
  lcd.setCursor(0, 1); lcd.print("Waiting...");
  // startup self-test
  setLEDs(true,false,false); delay(200);
  setLEDs(false,true,false); delay(200);
  setLEDs(false,false,true); delay(200);
  setLEDs(false,false,false);
}

void handle(String stage, int confPct) {
  lcd.clear();
  lcd.setCursor(0, 0);
  if (stage == "CN") {
    setLEDs(true, false, false);
    lcd.print("CN  Normal");
    beep(60);
  } else if (stage == "MCI") {
    setLEDs(false, true, false);
    lcd.print("MCI  Early");
    beep(120); delay(120); beep(120);
  } else if (stage == "AD") {
    setLEDs(false, false, true);
    lcd.print("AD  Alzheimer's");
    beep(700);
  } else {                     // UNK / uncertain / out-of-distribution
    setLEDs(false, false, false);
    lcd.print("Uncertain");
    lcd.setCursor(0, 1);
    lcd.print("check input");
    return;                    // no buzzer, no confidence line
  }
  lcd.setCursor(0, 1);
  lcd.print("Confidence: ");
  lcd.print(confPct);
  lcd.print("%");
}

void parseLine(String line) {
  // expected: STAGE:MCI;CONF:0.71
  int sIdx = line.indexOf("STAGE:");
  int cIdx = line.indexOf("CONF:");
  if (sIdx < 0) return;
  String stage = "";
  int p = sIdx + 6;
  while (p < (int)line.length() && line[p] != ';') { stage += line[p]; p++; }
  stage.trim();
  int confPct = 0;
  if (cIdx >= 0) {
    float c = line.substring(cIdx + 5).toFloat();  // 0..1
    confPct = (int)(c * 100.0 + 0.5);
  }
  handle(stage, confPct);
}

void loop() {
  while (Serial.available()) {
    char ch = (char)Serial.read();
    if (ch == '\n') { parseLine(buf); buf = ""; }
    else if (ch != '\r') { buf += ch; if (buf.length() > 64) buf = ""; }
  }
}

/*
 * PARALLEL LCD alternative (no I2C backpack):
 *   #include <LiquidCrystal.h>
 *   LiquidCrystal lcd(12, 11, 5, 4, 3, 2);   // RS,E,D4,D5,D6,D7 (move BUZZER)
 *   Replace lcd.init()/lcd.backlight() with lcd.begin(16,2);
 */
