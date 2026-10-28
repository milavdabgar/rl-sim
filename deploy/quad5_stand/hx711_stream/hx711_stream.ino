// Load cell -> serial for deploy/quad5_stand/log_stand.py: one signed HX711 reading per line, as fast as the
// HX711 converts (80 Hz with its RATE pin high; most green breakout boards tie RATE low = 10 Hz, see README).
// Arduino Nano: HX711 DOUT -> D3, SCK -> D2, VCC -> 5V, GND -> GND. No library needed.

const int PIN_DOUT = 3;
const int PIN_SCK = 2;

void setup() {
  pinMode(PIN_SCK, OUTPUT);
  pinMode(PIN_DOUT, INPUT);
  digitalWrite(PIN_SCK, LOW);
  Serial.begin(115200);
}

long readHx711() {
  long v = 0;
  noInterrupts();                       // SCK high for more than 60 us powers the HX711 down
  for (int i = 0; i < 24; i++) {
    digitalWrite(PIN_SCK, HIGH);
    delayMicroseconds(1);
    v = (v << 1) | digitalRead(PIN_DOUT);
    digitalWrite(PIN_SCK, LOW);
    delayMicroseconds(1);
  }
  digitalWrite(PIN_SCK, HIGH);          // 25th pulse: channel A, gain 128 for the next conversion
  delayMicroseconds(1);
  digitalWrite(PIN_SCK, LOW);
  interrupts();
  if (v & 0x800000) v |= 0xFF000000;    // sign-extend 24 -> 32 bits
  return v;
}

void loop() {
  if (digitalRead(PIN_DOUT) == LOW) {   // DOUT goes low when a conversion is ready
    Serial.println(readHx711());
  }
}
