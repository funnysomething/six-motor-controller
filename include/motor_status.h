#pragma once
#include <stdint.h>

// One six-byte status-v2 range block. Compatible with a 32-byte slave TX buffer
// when appended three times to the existing 14-byte motor prefix.
inline void writeRangeStatusV2(uint8_t *block, uint8_t sensor, uint8_t state,
                              uint8_t sequence, uint16_t mm, bool seen,
                              uint32_t measuredAt, uint32_t now) {
  block[0] = 0xD1 + sensor;
  block[1] = ((sequence & 63) << 2) | (state & 3);
  block[2] = mm & 0xFF;
  block[3] = mm >> 8;
  const uint32_t age = (now - measuredAt) / 10;
  block[4] = !seen || age >= 254 ? 255 : age + 1;
  block[5] = block[0] ^ block[1] ^ block[2] ^ block[3] ^ block[4];
}

// Piezo blocks, appended after the 32-byte status so firmware without them and
// Pi code that reads 32 bytes keep working. Command block: marker 0xE1, a count
// of packets that passed the CRC (wraps at 256), the last such payload, XOR.
inline void writePiezoStatus(uint8_t *block, uint8_t goodCount, const uint8_t payload[3]) {
  block[0] = 0xE1;
  block[1] = goodCount;
  block[2] = payload[0];
  block[3] = payload[1];
  block[4] = payload[2];
  block[5] = block[0] ^ block[1] ^ block[2] ^ block[3] ^ block[4];
}

inline uint8_t piezoCounts(float value) {
  return value <= 0 ? 0 : value >= 254.5f ? 255 : (uint8_t)(value + 0.5f);
}

// Diagnostics block: marker 0xE2, packets that failed the CRC (wraps), peak
// 25 kHz and 30 kHz amplitude in ADC counts over the last second (255 = 255 or
// more), the larger detection threshold in counts (0 while calibrating or if
// the receiver did not start), XOR.
inline void writePiezoDiagnostics(uint8_t *block, uint8_t badCount, float peak0, float peak1,
                                  float threshold, bool running) {
  block[0] = 0xE2;
  block[1] = badCount;
  block[2] = piezoCounts(peak0);
  block[3] = piezoCounts(peak1);
  block[4] = running ? (piezoCounts(threshold) ? piezoCounts(threshold) : 1) : 0;
  block[5] = block[0] ^ block[1] ^ block[2] ^ block[3] ^ block[4];
}
