// Bench receiver for the piezo link, with debug output on USB serial (115200 baud).
//
// The submarine does not need this sketch: its motor firmware (src/six_motor_i2c.cpp) runs the
// same decoder, include/piezo_fsk.h, and passes commands to the Pi over I2C. That firmware has no
// serial output, because UART0 belongs to a sonar. Flash this onto a spare ESP32, or onto the
// motor ESP32 for a bench session only (then flash the motor firmware back), to see tone levels,
// thresholds and every packet while you tune the piezo circuit.
//
// Input: IO32 (ADC1 channel 4), as on the submarine. Board: ESP32 NodeMCU. Needs Arduino-ESP32
// core 2.x for the legacy I2S built-in ADC driver.
//
// Startup: keep the transmitter OFF for about 2 s after reset, until "Running" appears.

#include <driver/adc.h>
#include <driver/i2s.h>

#include "piezo_fsk.h"

#define I2S_PORT          I2S_NUM_0
#define PIEZO_ADC_CHANNEL ADC1_CHANNEL_4   // IO32; ADC1_CHANNEL_5 is IO33

const char *DIRECTION_NAMES[] = {"stop", "forward", "back", "left", "right", "up", "down", "yaw_left", "yaw_right"};

piezo::Receiver receiver;
uint16_t buffer[piezo::BLOCK], samples[piezo::BLOCK];
unsigned long lastStat = 0;
unsigned int good = 0, bad = 0, blocks = 0;
bool announced = false;

void startAdc() {
  adc1_config_width(ADC_WIDTH_BIT_12);
  adc1_config_channel_atten(PIEZO_ADC_CHANNEL, ADC_ATTEN_DB_12);
  i2s_config_t cfg = {};
  cfg.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX | I2S_MODE_ADC_BUILT_IN);
  cfg.sample_rate = (uint32_t)piezo::SAMPLE_HZ;
  cfg.bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT;
  cfg.channel_format = I2S_CHANNEL_FMT_ONLY_LEFT;
  cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  cfg.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
  cfg.dma_buf_count = 64;
  cfg.dma_buf_len = piezo::BLOCK;
  cfg.use_apll = false;
  i2s_driver_install(I2S_PORT, &cfg, 0, NULL);
  i2s_set_adc_mode(ADC_UNIT_1, PIEZO_ADC_CHANNEL);
  i2s_adc_enable(I2S_PORT);
}

void setup() {
  Serial.begin(115200);
  delay(500);
  startAdc();
  Serial.println("Piezo bench receiver on IO32: 100 baud, 25/30 kHz FSK. Measuring the noise floor; "
                 "keep the transmitter OFF.");
  lastStat = millis();
}

void loop() {
  size_t bytesRead = 0;
  if (i2s_read(I2S_PORT, buffer, sizeof(buffer), &bytesRead, portMAX_DELAY) != ESP_OK ||
      bytesRead < sizeof(buffer)) return;
  for (int i = 0; i < piezo::BLOCK; ++i) samples[i] = 4095 - (buffer[i ^ 1] & 0x0FFF);  // as the motor firmware
  ++blocks;

  const piezo::Event event = receiver.feed(samples);
  if (!announced && !receiver.calibrating()) {
    announced = true;
    Serial.printf("Thresholds 25k=%.1f 30k=%.1f counts. Running.\n", receiver.thr0, receiver.thr1);
  }
  if (event == piezo::PACKET_OK) {
    ++good;
    const uint8_t *p = receiver.payload;
    const uint8_t dir = p[0] & 0x0F;
    Serial.printf("[%lu ms] packet %02X %02X %02X  #%u: %s for %.1f s at %u%%\n", millis(), p[0], p[1], p[2],
                  p[0] >> 4, dir < 9 ? DIRECTION_NAMES[dir] : "unknown", p[1] / 10.0, p[2]);
  } else if (event == piezo::PACKET_BAD_CRC) {
    ++bad;
    Serial.printf("[%lu ms] CRC FAIL\n", millis());
  }

  if (millis() - lastStat >= 1000) {
    const unsigned long dt = millis() - lastStat;
    lastStat = millis();
    float peak0, peak1;
    uint32_t clipped;
    receiver.takePeaks(peak0, peak1, clipped);
    Serial.printf("blocks/s=%lu (should be ~1000) | peak 25k=%.0f 30k=%.0f | thr %.0f/%.0f | clipped=%u | "
                  "packets ok=%u bad=%u\n", blocks * 1000UL / dt, peak0, peak1, receiver.thr0, receiver.thr1,
                  (unsigned)clipped, good, bad);
    blocks = 0;
  }
}
