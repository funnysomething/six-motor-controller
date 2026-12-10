/*
 * ESP32 100-baud acoustic FSK transmitter for move commands to the submarine
 * (counterpart of arduino/piezo_receiver, which runs in the hull).
 *
 * Signal format
 *   100 baud, every bit = 5 ms tone + 5 ms silence (10 ms per bit)
 *   bit 0 = 25 kHz tone, bit 1 = 30 kHz tone
 *   packet = 8-bit preamble | 8-bit sync | 3-byte payload | 8-bit CRC-8  (MSB first), 480 ms
 *   payload = [counter << 4 | direction] [duration, 0.1 s units] [strength, percent]
 *
 * The tone frequencies come from the LEDC hardware PWM peripheral (50 % duty), so they
 * are exact and jitter-free. The 5 ms / 5 ms envelope is timed against esp_timer's
 * microsecond clock using absolute deadlines, so there is no accumulated drift.
 *
 * Wiring:  GPIO18 --[100-220 ohm]-- piezo -- GND   (piezo in the water)
 *
 * Board: ESP32 NodeMCU (nodemcu-32s). Builds on Arduino-ESP32 core 2.x (the repo's PlatformIO
 * platform, espressif32@6.12.0) and on core 3.x: the LEDC calls differ and are wrapped below.
 *
 * Usage (Serial Monitor, 115200 baud, line ending = Newline):
 *   forward 3 40          forward for 3 s at 40 % thruster strength
 *   up 2.5 30 5 400       up for 2.5 s at 30 %, sent 5 times 400 ms apart
 *   stop                  stop the running move (sent 3 times)
 *   yaw_left 1 25 dry     print the packet only, don't transmit
 * Directions: stop forward back left right up down yaw_left yaw_right
 * Duration 0.1-25.5 s, strength 0-100 %. Each command is sent DEFAULT_REPEAT times; the copies
 * share a message counter, so the submarine runs the first copy it hears and drops the rest.
 *
 * Keep the PROTOCOL constants identical to the receiver and to acoustic_remote.py on the Pi.
 */

#include <Arduino.h>
#include "esp_arduino_version.h"
#include "esp_timer.h"

// ---------------- Protocol (must match the receiver) ----------------
const uint8_t  PREAMBLE  = 0xAA;   // 10101010
const uint8_t  SYNC_WORD = 0xD3;   // 11010011
const uint32_t FREQ_0    = 25000;  // bit 0
const uint32_t FREQ_1    = 30000;  // bit 1
const uint32_t TONE_US   = 5000;   // tone length
const uint32_t GAP_US    = 5000;   // silence after every tone
const int      PAYLOAD_BYTES = 3;
const int      PACKET_BYTES  = PAYLOAD_BYTES + 3;   // preamble, sync, payload, CRC

const char *DIRECTIONS[] = {"stop", "forward", "back", "left", "right", "up", "down", "yaw_left", "yaw_right"};
const int  DIRECTION_COUNT = sizeof(DIRECTIONS) / sizeof(DIRECTIONS[0]);

const int     GPIO_PIN   = 18;
const uint8_t PWM_RES    = 8;                      // bits of duty resolution
const uint32_t DUTY_50   = 1 << (PWM_RES - 1);     // 50 % square wave

const uint8_t  DEFAULT_REPEAT       = 3;
const uint32_t DEFAULT_INTERVAL_MS  = 300;

uint8_t counter = 0;                               // message counter, 0-15, one per command

// ---------------- LEDC, core 2.x and 3.x ----------------
// Core 3.x addresses LEDC by pin; core 2.x by channel, attached to the pin once.
#if ESP_ARDUINO_VERSION_MAJOR >= 3
bool toneBegin() { return ledcAttach(GPIO_PIN, FREQ_0, PWM_RES); }
void toneOn(uint32_t freq) { ledcChangeFrequency(GPIO_PIN, freq, PWM_RES); ledcWrite(GPIO_PIN, DUTY_50); }
void toneOff() { ledcWrite(GPIO_PIN, 0); }
#else
const uint8_t LEDC_CHANNEL = 0;
bool toneBegin() {
  if (ledcSetup(LEDC_CHANNEL, FREQ_0, PWM_RES) == 0) return false;
  ledcAttachPin(GPIO_PIN, LEDC_CHANNEL);
  return true;
}
void toneOn(uint32_t freq) { ledcChangeFrequency(LEDC_CHANNEL, freq, PWM_RES); ledcWrite(LEDC_CHANNEL, DUTY_50); }
void toneOff() { ledcWrite(LEDC_CHANNEL, 0); }
#endif

// ---------------- Packet building ----------------
// CRC-8 of the payload: polynomial 0x07, start 0. Must match computeChecksum() in the receiver.
uint8_t computeChecksum(const uint8_t *payload, size_t len) {
  uint8_t crc = 0;
  for (size_t i = 0; i < len; i++) {
    crc ^= payload[i];
    for (int b = 0; b < 8; b++) crc = (crc & 0x80) ? (uint8_t)((crc << 1) ^ 0x07) : (uint8_t)(crc << 1);
  }
  return crc;
}

void buildPacket(const uint8_t payload[PAYLOAD_BYTES], uint8_t packet[PACKET_BYTES]) {
  packet[0] = PREAMBLE;
  packet[1] = SYNC_WORD;
  memcpy(packet + 2, payload, PAYLOAD_BYTES);
  packet[2 + PAYLOAD_BYTES] = computeChecksum(payload, PAYLOAD_BYTES);
}

// ---------------- Timing helpers ----------------
// Spin until the absolute deadline (esp_timer microseconds) has passed.
static inline void waitUntil(int64_t deadline_us) {
  while (esp_timer_get_time() < deadline_us) {
    // busy-wait for accuracy; keep it tight
  }
}

// Send one bit: tone for TONE_US, silence for GAP_US. `t` is the running absolute time
// of the bit's start; returns the start time of the next bit.
static int64_t sendBit(int bit, int64_t t) {
  toneOn(bit ? FREQ_1 : FREQ_0);
  t += TONE_US;
  waitUntil(t);
  toneOff();                                 // silence, pin held low
  t += GAP_US;
  waitUntil(t);
  return t;
}

void sendPacket(const uint8_t packet[PACKET_BYTES]) {
  int64_t t = esp_timer_get_time() + 1000;   // small lead-in so the first bit isn't short
  waitUntil(t);
  for (int i = 0; i < PACKET_BYTES; i++) {
    for (int b = 7; b >= 0; b--) {
      t = sendBit((packet[i] >> b) & 1, t);
    }
  }
  toneOff();                                 // never leave DC on the piezo
}

// ---------------- Command handling ----------------
int directionCode(const String &name) {
  for (int i = 0; i < DIRECTION_COUNT; i++)
    if (name.equalsIgnoreCase(DIRECTIONS[i])) return i;
  return -1;
}

void printUsage() {
  Serial.println("Enter: <direction> <seconds> <percent> [repeat] [interval_ms] [dry]   e.g.  forward 3 40");
  Serial.print("Directions:");
  for (int i = 0; i < DIRECTION_COUNT; i++) { Serial.print(' '); Serial.print(DIRECTIONS[i]); }
  Serial.println();
}

void handleLine(String line) {
  line.trim();
  if (line.length() == 0) return;

  // Tokenise: direction [seconds percent] [repeat] [interval_ms] [dry]
  String tok[6];
  int n = 0, start = 0;
  while (n < 6 && start < (int)line.length()) {
    int sp = line.indexOf(' ', start);
    if (sp < 0) sp = line.length();
    if (sp > start) tok[n++] = line.substring(start, sp);
    start = sp + 1;
  }

  int dir = directionCode(tok[0]);
  if (dir < 0) { printUsage(); return; }

  bool dry = false;
  float numbers[4] = {0, 0, DEFAULT_REPEAT, DEFAULT_INTERVAL_MS};
  int numIdx = dir == 0 ? 2 : 0;             // stop takes no seconds or percent
  for (int i = 1; i < n; i++) {
    if (tok[i].equalsIgnoreCase("dry")) { dry = true; continue; }
    if (numIdx < 4) numbers[numIdx++] = tok[i].toFloat();
  }
  if (dir != 0 && numIdx < 2) { printUsage(); return; }

  long tenths = lroundf(numbers[0] * 10);
  long percent = lroundf(numbers[1]);
  if (dir != 0 && (tenths < 1 || tenths > 255)) { Serial.println("seconds must be 0.1-25.5"); return; }
  if (percent < 0 || percent > 100) { Serial.println("percent must be 0-100"); return; }
  long repeat = numbers[2] < 1 ? 1 : (long)numbers[2];
  long intervalMs = numbers[3] < 0 ? 0 : (long)numbers[3];

  counter = (counter + 1) & 0x0F;
  uint8_t payload[PAYLOAD_BYTES] = {(uint8_t)((counter << 4) | dir), (uint8_t)tenths, (uint8_t)percent};
  uint8_t packet[PACKET_BYTES];
  buildPacket(payload, packet);

  Serial.printf("command #%u: %s for %.1f s at %ld%%\n", counter, DIRECTIONS[dir], tenths / 10.0, percent);
  Serial.print("packet bytes:");
  for (int i = 0; i < PACKET_BYTES; i++) Serial.printf(" %02X", packet[i]);
  Serial.println();
  Serial.printf("duration    : %lu ms per packet\n",
                (unsigned long)(PACKET_BYTES * 8 * (TONE_US + GAP_US) / 1000));
  if (dry) return;

  for (long k = 0; k < repeat; k++) {
    sendPacket(packet);
    Serial.printf("sent copy %ld/%ld\n", k + 1, repeat);
    if (k + 1 < repeat) delay(intervalMs);
  }
}

// ---------------- Arduino entry points ----------------
void setup() {
  Serial.begin(115200);
  delay(300);

  if (!toneBegin()) {
    Serial.println("LEDC attach failed");
    while (true) delay(1000);
  }
  toneOff();   // idle low

  Serial.println("ESP32 FSK transmitter ready.");
  printUsage();
}

void loop() {
  if (Serial.available()) {
    handleLine(Serial.readStringUntil('\n'));
  }
}
