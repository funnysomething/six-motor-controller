#include <Arduino.h>
#include <Wire.h>
#include "underwater_uart.h"
#include "motor_status.h"
#include "piezo_fsk.h"
#include <driver/adc.h>
#include <driver/i2s.h>
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>

namespace {
// Firmware PWM channel order; the Pi maps logical motors to these channels.
constexpr uint8_t PWM_PINS[] = {4, 13, 12, 16, 17, 18};
constexpr size_t MOTOR_COUNT = sizeof(PWM_PINS);
constexpr uint8_t I2C_ADDRESS = 0x32, I2C_SDA = 23, I2C_SCL = 22;
constexpr uint32_t WATCHDOG_MS = 1000;
// Status: 32 bytes as before, then the piezo command and diagnostics blocks.
// A Pi that reads 32 bytes never sees the piezo blocks.
constexpr size_t COMMAND_SIZE = 13, STATUS_SIZE = 44;
// ESP32 directions: sensor TX connects to RX; sensor RX connects to TX.
constexpr uint8_t ULTRASONIC_RX = 26, ULTRASONIC_TX = 25;
constexpr uint8_t ULTRASONIC_2_RX = 3, ULTRASONIC_2_TX = 1; // RXD0, TXD0.
constexpr uint8_t ULTRASONIC_3_RX = 19, ULTRASONIC_3_TX = 21;
constexpr size_t SENSOR_COUNT = 3;
// Rotate pings to reduce interference: each sensor is requested every 300 ms.
constexpr uint32_t ULTRASONIC_SLOT_MS = 100;
HardwareSerial *const sensorPorts[] = {&Serial2, &Serial, &Serial1};
UnderwaterUartSensor sensors[SENSOR_COUNT];
constexpr uint8_t VERSION = 1, COMMAND_MAGIC = 0xA5, STATUS_MAGIC = 0x5A;
constexpr uint8_t NEEDS_STOP = 1, TIMED_OUT = 2;

SemaphoreHandle_t stateMutex;
uint8_t percentages[MOTOR_COUNT] = {};
uint8_t sequence[4] = {};
uint8_t flags = NEEDS_STOP;
uint32_t lastCommandAt = 0;
uint16_t distanceMm[SENSOR_COUNT] = {};
// 0 = waiting, 1 = valid, 2 = no underwater echo/range, 3 = no valid UART reply.
uint8_t ultrasonicState[SENSOR_COUNT] = {};
// Status v2: each completed measurement or timeout advances the sequence, so
// the Pi can tell a fresh reading from a repeated one and knows its age.
uint8_t measurementSequence[SENSOR_COUNT] = {};
uint32_t measurementAt[SENSOR_COUNT] = {};
bool measurementSeen[SENSOR_COUNT] = {};

// Piezo receiver: the piezo signal on IO32 (ADC1 channel 4), sampled at 100 kHz
// by the I2S built-in ADC. IO33 is left as an undriven input. To use IO33 for
// the signal instead, set PIEZO_ADC_CHANNEL to ADC1_CHANNEL_5.
constexpr adc1_channel_t PIEZO_ADC_CHANNEL = ADC1_CHANNEL_4;
constexpr i2s_port_t PIEZO_I2S = I2S_NUM_0;
uint8_t piezoGood = 0, piezoBad = 0;
uint8_t piezoPayload[piezo::PAYLOAD_BYTES] = {};
float piezoPeak0 = 0, piezoPeak1 = 0, piezoThreshold = 0;
bool piezoRunning = false;

uint8_t checksum(const uint8_t *data, size_t count) {
  uint8_t result = 0;
  for (size_t i = 0; i < count; ++i) result ^= data[i];
  return result;
}

// Caller holds stateMutex. Each motor has its own continuously running PWM.
void applyPwm(const uint8_t *values) {
  for (size_t motor = 0; motor < MOTOR_COUNT; ++motor) {
    ledcWrite(motor, (values[motor] * 255U + 50U) / 100U);
    percentages[motor] = values[motor];
  }
}

void makeStatus(uint8_t *reply) {
  xSemaphoreTake(stateMutex, portMAX_DELAY);
  reply[0] = STATUS_MAGIC;
  reply[1] = 2; // Status v2; the command format stays at v1.
  memcpy(reply + 2, sequence, sizeof(sequence));
  reply[6] = flags;
  memcpy(reply + 7, percentages, MOTOR_COUNT);
  const uint32_t now = millis();
  for (size_t sensor = 0; sensor < SENSOR_COUNT; ++sensor) {
    writeRangeStatusV2(reply + 14 + sensor * 6, sensor, ultrasonicState[sensor],
                       measurementSequence[sensor], distanceMm[sensor],
                       measurementSeen[sensor], measurementAt[sensor], now);
  }
  writePiezoStatus(reply + 32, piezoGood, piezoPayload);
  writePiezoDiagnostics(reply + 38, piezoBad, piezoPeak0, piezoPeak1, piezoThreshold, piezoRunning);
  xSemaphoreGive(stateMutex);
  reply[13] = checksum(reply, 13);
}

void publishUltrasonic(size_t sensor) {
  xSemaphoreTake(stateMutex, portMAX_DELAY);
  distanceMm[sensor] = sensors[sensor].distance;
  ultrasonicState[sensor] = sensors[sensor].state;
  measurementSequence[sensor] = (measurementSequence[sensor] + 1) & 63;
  measurementAt[sensor] = millis();
  measurementSeen[sensor] = true;
  xSemaphoreGive(stateMutex);
}

void sampleUltrasonic() {
  static uint32_t requestedAt = 0;
  static size_t nextSensor = 0;
  static bool started = false;
  const uint32_t now = millis();
  // The sensor needs up to 500 ms after power-on before accepting requests.
  if (!started) {
    if (now < 500) return;
    started = true;
  }
  for (size_t sensor = 0; sensor < SENSOR_COUNT; ++sensor) {
    if (sensors[sensor].poll(*sensorPorts[sensor], now)) publishUltrasonic(sensor);
  }
  if (now - requestedAt >= ULTRASONIC_SLOT_MS) {
    sensors[nextSensor].request(*sensorPorts[nextSensor], now);
    nextSensor = (nextSensor + 1) % SENSOR_COUNT;
    requestedAt = now;
  }
}

void receiveCommand(int count) {
  uint8_t frame[COMMAND_SIZE];
  size_t received = 0;
  while (Wire.available()) {
    const uint8_t value = Wire.read();
    if (received < COMMAND_SIZE) frame[received] = value;
    ++received;
  }
  if (count != COMMAND_SIZE || received != COMMAND_SIZE ||
      frame[0] != COMMAND_MAGIC || frame[1] != VERSION ||
      frame[12] != checksum(frame, 12)) return;
  bool allStopped = true;
  for (size_t motor = 0; motor < MOTOR_COUNT; ++motor) {
    if (frame[6 + motor] > 100) return;
    if (frame[6 + motor] != 0) allStopped = false;
  }
  // Wire callbacks run in the I2C task, not an ISR. Serialize with watchdog.
  xSemaphoreTake(stateMutex, portMAX_DELAY);
  // Reset/link loss requires an acknowledged all-zero command before rearming.
  if (flags != 0 && !allStopped) {
    xSemaphoreGive(stateMutex);
    return;
  }
  applyPwm(frame + 6);
  memcpy(sequence, frame + 2, sizeof(sequence));
  lastCommandAt = millis();
  flags = 0;
  xSemaphoreGive(stateMutex);
}

bool startPiezoAdc() {
  if (adc1_config_width(ADC_WIDTH_BIT_12) != ESP_OK ||
      adc1_config_channel_atten(PIEZO_ADC_CHANNEL, ADC_ATTEN_DB_12) != ESP_OK) return false;
  i2s_config_t config = {};
  config.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX | I2S_MODE_ADC_BUILT_IN);
  config.sample_rate = (uint32_t)piezo::SAMPLE_HZ;
  config.bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT;
  config.channel_format = I2S_CHANNEL_FMT_ONLY_LEFT;
  config.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  config.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
  config.dma_buf_count = 64;  // 64 ms of buffering
  config.dma_buf_len = piezo::BLOCK;
  config.use_apll = false;
  if (i2s_driver_install(PIEZO_I2S, &config, 0, nullptr) != ESP_OK) return false;
  if (i2s_set_adc_mode(ADC_UNIT_1, PIEZO_ADC_CHANNEL) != ESP_OK ||
      i2s_adc_enable(PIEZO_I2S) != ESP_OK) {
    i2s_driver_uninstall(PIEZO_I2S);
    return false;
  }
  return true;
}

// Own task on core 0, below the I2C and loop work: it only reads the ADC and
// publishes packets for the Pi. Nothing here drives a motor, and if the ADC
// does not start the task ends and the rest of the firmware runs as before.
void piezoTask(void *) {
  if (!startPiezoAdc()) vTaskDelete(nullptr);
  static piezo::Receiver receiver;
  uint16_t buffer[piezo::BLOCK], samples[piezo::BLOCK];
  uint32_t blocks = 0;
  for (;;) {
    size_t bytesRead = 0;
    if (i2s_read(PIEZO_I2S, buffer, sizeof(buffer), &bytesRead, portMAX_DELAY) != ESP_OK ||
        bytesRead < sizeof(buffer)) continue;
    for (int i = 0; i < piezo::BLOCK; ++i) {
      // i ^ 1 undoes the I2S sample pair swap; core 2.x reads the ADC inverted.
      samples[i] = 4095 - (buffer[i ^ 1] & 0x0FFF);
    }
    const piezo::Event event = receiver.feed(samples);
    if (event != piezo::NONE) {
      xSemaphoreTake(stateMutex, portMAX_DELAY);
      if (event == piezo::PACKET_OK) {
        memcpy(piezoPayload, receiver.payload, sizeof(piezoPayload));
        ++piezoGood;
      } else {
        ++piezoBad;
      }
      xSemaphoreGive(stateMutex);
    }
    if (++blocks % 1000 == 0) {  // once a second
      float peak0, peak1;
      uint32_t clipped;
      receiver.takePeaks(peak0, peak1, clipped);
      const bool running = !receiver.calibrating();
      xSemaphoreTake(stateMutex, portMAX_DELAY);
      piezoPeak0 = peak0;
      piezoPeak1 = peak1;
      piezoThreshold = receiver.thr0 > receiver.thr1 ? receiver.thr0 : receiver.thr1;
      piezoRunning = running;
      xSemaphoreGive(stateMutex);
    }
  }
}

void requestStatus() {
  uint8_t reply[STATUS_SIZE];
  makeStatus(reply);
  Wire.write(reply, sizeof(reply));
}
} // namespace

void setup() {
  // UART0 belongs exclusively to sensor 2, with no debug logs.
  Serial.begin(115200, SERIAL_8N1, ULTRASONIC_2_RX, ULTRASONIC_2_TX);
  // Sensor 1: explicit mapping avoids UART2's GPIO16/17 motor PWM pins.
  Serial2.begin(115200, SERIAL_8N1, ULTRASONIC_RX, ULTRASONIC_TX);
  // Remap UART1 away from the classic ESP32's flash-connected default pins.
  Serial1.begin(115200, SERIAL_8N1, ULTRASONIC_3_RX, ULTRASONIC_3_TX);
  for (size_t motor = 0; motor < MOTOR_COUNT; ++motor) {
    pinMode(PWM_PINS[motor], OUTPUT);
    digitalWrite(PWM_PINS[motor], LOW);
    ledcSetup(motor, 1000, 8);
    ledcAttachPin(PWM_PINS[motor], motor);
    ledcWrite(motor, 0);
  }
  stateMutex = xSemaphoreCreateMutex();
  if (!stateMutex) {
    while (true) delay(1000);
  }
  // Start the receiver before the I2C slave. Keep the transmitter quiet for
  // 2 s after power-on while it measures the noise floor.
  xTaskCreatePinnedToCore(piezoTask, "piezo", 4096, nullptr, 1, nullptr, 0);
  Wire.onReceive(receiveCommand);
  Wire.onRequest(requestStatus);
  if (!Wire.begin(I2C_ADDRESS, I2C_SDA, I2C_SCL, 100000)) {
    while (true) delay(1000);
  }
  // Classic ESP32 needs an initial slave TX buffer. The Pi polls past stale
  // replies until sequence, percentages and flags match the applied command.
  uint8_t reply[STATUS_SIZE];
  makeStatus(reply);
  Wire.slaveWrite(reply, sizeof(reply));
}

void loop() {
  xSemaphoreTake(stateMutex, portMAX_DELAY);
  if (flags == 0 && millis() - lastCommandAt >= WATCHDOG_MS) {
    const uint8_t stopped[MOTOR_COUNT] = {};
    applyPwm(stopped);
    flags = NEEDS_STOP | TIMED_OUT;
  }
  xSemaphoreGive(stateMutex);
  sampleUltrasonic();
  delay(1);
}
