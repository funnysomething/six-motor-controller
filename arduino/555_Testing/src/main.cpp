#include <Arduino.h>

#define DIGITAL_INPUT_PIN 2

void setup() {
   Serial.begin(115200);
   pinMode(DIGITAL_INPUT_PIN, INPUT);
}

void loop() {
   // Read the 555 signal as a digital 0/1 value and plot it.
   Serial.print(">Reading:");
   Serial.println(digitalRead(DIGITAL_INPUT_PIN));
   delay(1);
}
