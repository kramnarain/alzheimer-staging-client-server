/*
 * Mega 2 — CAREGIVER ALERT STATION
 * ---------------------------------------------------------------
 * A remote mirror for a caregiver. Connected to the PC over its own USB
 * port. Receives the SAME line as Mega 1:
 *
 *      STAGE:MCI;CONF:0.71\n
 *
 * Idle it waits with both lights off, in step with Mega 1 (nothing has
 * been assessed yet). On MCI or AD it raises an alert:
 * a red light, a buzzer, and an LCD message that latches until
 * the next reading (or until the button is pressed to acknowledge).
 *
 * WIRING (Arduino Mega 2560)
 *   OK/GREEN  LED  -> D8   (+220R)
 *   ALERT/RED LED  -> D10  (+220R)
 *   BUZZER         -> D11  (active buzzer to GND)
 *   ACK BUTTON     -> D2   (button to GND, uses INPUT_PULLUP)
 *   I2C LCD        -> SDA=D20, SCL=D21 (addr 0x27)
 *
 * LIBRARY: "LiquidCrystal I2C". Baud 115200.
 */
#include <Wire.h>
#include <LiquidCrystal_I2C.h>

LiquidCrystal_I2C lcd(0x27, 16, 2);

const int PIN_OK    = 8;
const int PIN_ALERT = 10;
const int PIN_BUZZ  = 11;
const int PIN_ACK   = 2;

String buf = "";
bool   alerting = false;
unsigned long lastBeep = 0;

void setup() {
  pinMode(PIN_OK, OUTPUT); pinMode(PIN_ALERT, OUTPUT); pinMode(PIN_BUZZ, OUTPUT);
  pinMode(PIN_ACK, INPUT_PULLUP);
  Serial.begin(115200);
  lcd.init(); lcd.backlight();
  digitalWrite(PIN_OK, LOW); digitalWrite(PIN_ALERT, LOW); digitalWrite(PIN_BUZZ, LOW);
  lcd.setCursor(0, 0); lcd.print("Caregiver node");
  lcd.setCursor(0, 1); lcd.print("Waiting...");
}

void showOK() {
  alerting = false;
  digitalWrite(PIN_OK, HIGH); digitalWrite(PIN_ALERT, LOW); digitalWrite(PIN_BUZZ, LOW);
  lcd.clear(); lcd.setCursor(0,0); lcd.print("Status: OK");
}

void raiseAlert(String stage, int confPct) {
  alerting = true;
  digitalWrite(PIN_OK, LOW); digitalWrite(PIN_ALERT, HIGH);
  lcd.clear();
  lcd.setCursor(0, 0); lcd.print("** ALERT: "); lcd.print(stage); lcd.print(" **");
  lcd.setCursor(0, 1); lcd.print("Confidence: "); lcd.print(confPct); lcd.print("%");
}

void handle(String stage, int confPct) {
  if (stage == "MCI" || stage == "AD") { raiseAlert(stage, confPct); return; }
  if (stage == "UNK") {                 // uncertain / out-of-distribution
    digitalWrite(PIN_ALERT, LOW); digitalWrite(PIN_BUZZ, LOW); digitalWrite(PIN_OK, LOW);
    alerting = false;
    lcd.clear(); lcd.setCursor(0,0); lcd.print("Uncertain reading");
    lcd.setCursor(0,1); lcd.print("not classified");
    return;
  }
  // CN
  digitalWrite(PIN_ALERT, LOW); digitalWrite(PIN_BUZZ, LOW); digitalWrite(PIN_OK, HIGH);
  alerting = false;
  lcd.clear(); lcd.setCursor(0,0); lcd.print("Reading: CN");
  lcd.setCursor(0,1); lcd.print("Confidence: "); lcd.print(confPct); lcd.print("%");
}

void parseLine(String line) {
  int sIdx = line.indexOf("STAGE:");
  int cIdx = line.indexOf("CONF:");
  if (sIdx < 0) return;
  String stage = ""; int p = sIdx + 6;
  while (p < (int)line.length() && line[p] != ';') { stage += line[p]; p++; }
  stage.trim();
  int confPct = 0;
  if (cIdx >= 0) confPct = (int)(line.substring(cIdx + 5).toFloat() * 100.0 + 0.5);
  handle(stage, confPct);
}

void loop() {
  while (Serial.available()) {
    char ch = (char)Serial.read();
    if (ch == '\n') { parseLine(buf); buf = ""; }
    else if (ch != '\r') { buf += ch; if (buf.length() > 64) buf = ""; }
  }
  // pulse the buzzer while alerting (non-blocking)
  if (alerting && millis() - lastBeep > 900) {
    lastBeep = millis();
    digitalWrite(PIN_BUZZ, HIGH); delay(150); digitalWrite(PIN_BUZZ, LOW);
  }
  // acknowledge button silences the buzzer and clears the alert
  if (digitalRead(PIN_ACK) == LOW) showOK();
}
