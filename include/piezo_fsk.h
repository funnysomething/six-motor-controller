#pragma once
// 100-baud 25 kHz / 30 kHz FSK decoder for piezo move commands. No Arduino or ESP-IDF calls, so the
// motor firmware, the bench receiver sketch and the host test (test/piezo_fsk_test.cpp) share it.
//
// Signal (arduino/piezo_transmitter):
//   every bit = 5 ms tone + 5 ms silence; bit 0 = 25 kHz, bit 1 = 30 kHz
//   packet = preamble 0xAA | sync 0xD3 | 3-byte payload | CRC-8 of the payload, MSB first
//   payload = [counter << 4 | direction] [duration, 0.1 s units] [strength, percent]
// The Pi reads the payload meaning (raspberry_pi/stabilization/acoustic_remote.py); this file only
// finds packets and checks the CRC.
//
// Detector, from the team's esp32_fsk_receiver sketch: 100 kHz sampling in 1 ms blocks of 100
// samples, so 25 kHz and 30 kHz sit exactly on Goertzel bins. A first difference removes DC and
// low-frequency noise. A block holds a tone when the bin amplitude beats a threshold taken from
// idle noise and the bin holds a minimum share of the block's energy.
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace piezo {

constexpr float SAMPLE_HZ = 100000.0f;
constexpr int BLOCK = 100;  // samples per 1 ms block
constexpr float FREQ_0 = 25000.0f, FREQ_1 = 30000.0f;

constexpr uint8_t PREAMBLE = 0xAA, SYNC_WORD = 0xD3;
constexpr int PREAMBLE_MAX_ERR = 1;  // bit errors tolerated in the preamble; the sync must be exact
constexpr int PAYLOAD_BYTES = 3;
constexpr int PACKET_BITS = 8 * (PAYLOAD_BYTES + 1);  // payload + CRC, after preamble and sync

// Bit timing, in 1 ms blocks.
constexpr int MIN_TONE_BLOCKS = 2;   // shorter bursts are glitches (expected 5-6)
constexpr int MAX_TONE_BLOCKS = 8;   // longer is not our signal
constexpr int END_QUIET_BLOCKS = 2;  // this many silent blocks end a tone (gap is 5)
constexpr int MIN_GAP = 7;           // tone start to tone start, expected 10
constexpr int MAX_GAP = 13;
constexpr int BIT_TIMEOUT = 25;      // no tone for this long abandons the packet

// Detector tuning.
constexpr float AMP_MULT = 4.0f;     // threshold = idle mean amplitude in the bin x this
constexpr float AMP_FLOOR = 3.0f;    // never below this many ADC counts
constexpr float RATIO_THRESH = 0.05f;
constexpr int CLIP_LOW = 50, CLIP_HIGH = 4045;
constexpr int CAL_BLOCKS = 1500;     // 1.5 s of idle noise at start-up

// CRC-8, polynomial 0x07, start 0. Same as the transmitter and acoustic_remote.crc8.
inline uint8_t crc8(const uint8_t *data, int count) {
  uint8_t crc = 0;
  for (int i = 0; i < count; ++i) {
    crc ^= data[i];
    for (int b = 0; b < 8; ++b) crc = (crc & 0x80) ? (uint8_t)((crc << 1) ^ 0x07) : (uint8_t)(crc << 1);
  }
  return crc;
}

struct BlockResult {
  float ratio0, ratio1;  // share of the block's high-passed energy in each bin
  float amp0, amp1;      // tone amplitude in ADC counts
  int rawMin, rawMax;
};

enum Event { NONE = 0, PACKET_OK = 1, PACKET_BAD_CRC = 2 };

class Receiver {
 public:
  uint8_t payload[PAYLOAD_BYTES] = {};  // last packet that passed the CRC
  float thr0 = 20.0f, thr1 = 20.0f;     // amplitude thresholds, set by calibration
  // Peaks since the last takePeaks(), for bring-up without a serial port.
  float peak0 = 0, peak1 = 0;
  uint32_t clippedBlocks = 0;

  explicit Receiver(float sampleHz = SAMPLE_HZ) {
    coeff0_ = 2.0f * cosf(2.0f * (float)M_PI * FREQ_0 / sampleHz);
    coeff1_ = 2.0f * cosf(2.0f * (float)M_PI * FREQ_1 / sampleHz);
    gain0_ = 2.0f * sinf((float)M_PI * FREQ_0 / sampleHz);  // first-difference gain at each tone
    gain1_ = 2.0f * sinf((float)M_PI * FREQ_1 / sampleHz);
  }

  bool calibrating() const { return calLeft_ > 0; }

  // Feed one block of BLOCK 12-bit samples. Returns PACKET_OK (payload holds the packet),
  // PACKET_BAD_CRC, or NONE. The first CAL_BLOCKS blocks measure the noise floor and decode nothing.
  Event feed(const uint16_t *samples) {
    BlockResult r;
    analyze(samples, r);
    if (r.amp0 > peak0) peak0 = r.amp0;
    if (r.amp1 > peak1) peak1 = r.amp1;
    const bool clipped = r.rawMin <= CLIP_LOW || r.rawMax >= CLIP_HIGH;
    if (clipped) ++clippedBlocks;
    if (calLeft_ > 0) {
      calibrate(r);
      return NONE;
    }
    return processBlock(classify(r, clipped), r.amp0, r.amp1);
  }

  void analyze(const uint16_t *samples, BlockResult &r) {
    float q1a = 0, q2a = 0, q1b = 0, q2b = 0, sumsq = 0;
    r.rawMin = 4095;
    r.rawMax = 0;
    for (int i = 0; i < BLOCK; ++i) {
      const int raw = samples[i] & 0x0FFF;
      if (raw < r.rawMin) r.rawMin = raw;
      if (raw > r.rawMax) r.rawMax = raw;
      const float s = (float)raw;
      const float d = s - prev_;  // first difference = high-pass
      prev_ = s;
      sumsq += d * d;
      const float q0a = d + coeff0_ * q1a - q2a;
      q2a = q1a;
      q1a = q0a;
      const float q0b = d + coeff1_ * q1b - q2b;
      q2b = q1b;
      q1b = q0b;
    }
    float pow0 = q1a * q1a + q2a * q2a - coeff0_ * q1a * q2a;
    float pow1 = q1b * q1b + q2b * q2b - coeff1_ * q1b * q2b;
    if (pow0 < 0) pow0 = 0;
    if (pow1 < 0) pow1 = 0;
    if (sumsq < 1.0f) sumsq = 1.0f;
    r.ratio0 = pow0 / ((float)BLOCK * sumsq);
    r.ratio1 = pow1 / ((float)BLOCK * sumsq);
    r.amp0 = 2.0f * sqrtf(pow0) / BLOCK / gain0_;
    r.amp1 = 2.0f * sqrtf(pow1) / BLOCK / gain1_;
  }

  void takePeaks(float &p0, float &p1, uint32_t &clipped) {
    p0 = peak0;
    p1 = peak1;
    clipped = clippedBlocks;
    peak0 = peak1 = 0;
    clippedBlocks = 0;
  }

 private:
  float coeff0_, coeff1_, gain0_, gain1_;
  float prev_ = 0;
  int calLeft_ = CAL_BLOCKS + 100;  // the first 100 blocks settle the high-pass and are not counted
  double calSum0_ = 0, calSum1_ = 0;
  int calCount_ = 0;

  enum ToneState { SILENCE, TONE, JAM };
  ToneState rxs_ = SILENCE;
  uint32_t blockIdx_ = 0, toneStartIdx_ = 0, lastStartIdx_ = 0;
  bool haveLast_ = false;
  int toneBlocks_ = 0, quietRun_ = 0;
  float sum0_ = 0, sum1_ = 0;

  bool reading_ = false;  // false: hunting for preamble + sync
  uint16_t shiftReg_ = 0;
  uint8_t rxBytes_[PAYLOAD_BYTES + 1] = {};
  int bitsGot_ = 0;

  void calibrate(const BlockResult &r) {
    --calLeft_;
    if (calLeft_ >= CAL_BLOCKS) return;
    calSum0_ += r.amp0;
    calSum1_ += r.amp1;
    ++calCount_;
    if (calLeft_ == 0) {
      const float idle0 = (float)(calSum0_ / calCount_), idle1 = (float)(calSum1_ / calCount_);
      thr0 = idle0 * AMP_MULT > AMP_FLOOR ? idle0 * AMP_MULT : AMP_FLOOR;
      thr1 = idle1 * AMP_MULT > AMP_FLOOR ? idle1 * AMP_MULT : AMP_FLOOR;
    }
  }

  // 0 = no tone, 1 = 25 kHz (bit 0), 2 = 30 kHz (bit 1)
  int classify(const BlockResult &r, bool clipped) const {
    if (clipped) return 0;
    const bool h0 = r.amp0 > thr0 && r.ratio0 > RATIO_THRESH;
    const bool h1 = r.amp1 > thr1 && r.ratio1 > RATIO_THRESH;
    if (h0 && h1) return r.amp0 >= r.amp1 ? 1 : 2;
    if (h0) return 1;
    if (h1) return 2;
    return 0;
  }

  void resetHunt() {
    reading_ = false;
    shiftReg_ = 0;
    bitsGot_ = 0;
  }

  Event onBit(int bit) {
    if (!reading_) {
      shiftReg_ = (uint16_t)((shiftReg_ << 1) | bit);
      const uint8_t pre = (uint8_t)(shiftReg_ >> 8), syn = (uint8_t)(shiftReg_ & 0xFF);
      if (syn == SYNC_WORD && __builtin_popcount(pre ^ PREAMBLE) <= PREAMBLE_MAX_ERR) {
        reading_ = true;
        bitsGot_ = 0;
        memset(rxBytes_, 0, sizeof(rxBytes_));
      }
      return NONE;
    }
    const int byteIdx = bitsGot_ >> 3;
    rxBytes_[byteIdx] = (uint8_t)((rxBytes_[byteIdx] << 1) | bit);
    if (++bitsGot_ < PACKET_BITS) return NONE;
    const bool ok = crc8(rxBytes_, PAYLOAD_BYTES) == rxBytes_[PAYLOAD_BYTES];
    if (ok) memcpy(payload, rxBytes_, PAYLOAD_BYTES);
    resetHunt();
    return ok ? PACKET_OK : PACKET_BAD_CRC;
  }

  Event processBlock(int cls, float a0, float a1) {
    ++blockIdx_;
    const bool tone = cls != 0;
    switch (rxs_) {
      case SILENCE:
        if (tone) {
          rxs_ = TONE;
          toneStartIdx_ = blockIdx_;
          toneBlocks_ = 1;
          quietRun_ = 0;
          sum0_ = cls == 1 ? a0 : 0;
          sum1_ = cls == 2 ? a1 : 0;
        } else if (haveLast_ && blockIdx_ - lastStartIdx_ > (uint32_t)BIT_TIMEOUT) {
          resetHunt();  // transmission ended or lost
          haveLast_ = false;
        }
        return NONE;
      case TONE:
        if (tone) {
          quietRun_ = 0;
          ++toneBlocks_;
          if (cls == 1) sum0_ += a0; else sum1_ += a1;
          if (toneBlocks_ > MAX_TONE_BLOCKS) {  // too long: interference, not a bit
            resetHunt();
            haveLast_ = false;
            rxs_ = JAM;
            quietRun_ = 0;
          }
          return NONE;
        }
        if (++quietRun_ < END_QUIET_BLOCKS) return NONE;
        rxs_ = SILENCE;
        if (toneBlocks_ < MIN_TONE_BLOCKS) return NONE;  // glitch
        if (haveLast_) {
          const uint32_t gap = toneStartIdx_ - lastStartIdx_;
          if (gap < (uint32_t)MIN_GAP || gap > (uint32_t)MAX_GAP) resetHunt();
        }
        haveLast_ = true;
        lastStartIdx_ = toneStartIdx_;
        return onBit(sum1_ > sum0_ ? 1 : 0);
      case JAM:
        quietRun_ = tone ? 0 : quietRun_ + 1;
        if (quietRun_ >= 3) rxs_ = SILENCE;
        return NONE;
    }
    return NONE;
  }
};

}  // namespace piezo
