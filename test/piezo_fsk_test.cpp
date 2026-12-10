// Feeds synthesized piezo FSK packets through include/piezo_fsk.h on the host.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "motor_status.h"
#include "piezo_fsk.h"

namespace {
const double PI = 3.14159265358979323846;

struct Signal {
  std::vector<uint16_t> samples;
  unsigned seed = 12345;
  double phase = 0;

  double noise(double amplitude) {
    seed = seed * 1103515245u + 12345u;
    return amplitude * (((seed >> 16) & 0x7FFF) / 16384.0 - 1.0);
  }
  void quiet(int count, double noiseCounts = 4) {
    for (int i = 0; i < count; ++i) push(2048 + noise(noiseCounts));
  }
  void tone(double hz, int count, double amplitude, double noiseCounts = 4) {
    for (int i = 0; i < count; ++i) {
      phase += 2 * PI * hz / piezo::SAMPLE_HZ;
      push(2048 + amplitude * std::sin(phase) + noise(noiseCounts));
    }
  }
  void push(double value) {
    if (value < 0) value = 0;
    if (value > 4095) value = 4095;
    samples.push_back((uint16_t)std::lround(value));
  }
  // 100 baud: 5 ms tone, 5 ms quiet per bit, MSB first.
  void packet(const uint8_t *bytes, int count, double amplitude) {
    for (int i = 0; i < count; ++i)
      for (int b = 7; b >= 0; --b) {
        tone(((bytes[i] >> b) & 1) ? piezo::FREQ_1 : piezo::FREQ_0, 500, amplitude);
        quiet(500);
      }
  }
};

void makePacket(const uint8_t payload[3], uint8_t out[6]) {
  out[0] = piezo::PREAMBLE;
  out[1] = piezo::SYNC_WORD;
  for (int i = 0; i < 3; ++i) out[2 + i] = payload[i];
  out[5] = piezo::crc8(payload, 3);
}

// Runs the whole signal and counts events; the last good payload is left in rx.payload.
void run(piezo::Receiver &rx, const Signal &signal, int &ok, int &bad) {
  ok = bad = 0;
  for (size_t at = 0; at + piezo::BLOCK <= signal.samples.size(); at += piezo::BLOCK) {
    const piezo::Event event = rx.feed(&signal.samples[at]);
    if (event == piezo::PACKET_OK) ++ok;
    if (event == piezo::PACKET_BAD_CRC) ++bad;
  }
}

void check(bool condition, const char *what) {
  if (!condition) {
    std::fprintf(stderr, "FAILED: %s\n", what);
    std::exit(1);
  }
}
}  // namespace

int main() {
  const uint8_t check9[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
  check(piezo::crc8(check9, 9) == 0xF4, "CRC-8 check value");

  {  // Two commands, the second starting part-way into a 1 ms block.
    piezo::Receiver rx;
    Signal signal;
    signal.quiet((piezo::CAL_BLOCKS + 200) * piezo::BLOCK);
    const uint8_t forward[3] = {0x11, 30, 40}, yaw[3] = {0x28, 10, 25};
    uint8_t packet[6];
    makePacket(forward, packet);
    signal.packet(packet, 6, 300);
    signal.quiet(5037);
    makePacket(yaw, packet);
    signal.packet(packet, 6, 300);
    signal.quiet(5000);
    int ok, bad;
    run(rx, signal, ok, bad);
    check(!rx.calibrating(), "calibration finished");
    check(ok == 2 && bad == 0, "two packets decoded");
    check(rx.payload[0] == 0x28 && rx.payload[1] == 10 && rx.payload[2] == 25, "second payload");
  }

  {  // A flipped payload bit fails the CRC and is not reported as a command.
    piezo::Receiver rx;
    Signal signal;
    signal.quiet((piezo::CAL_BLOCKS + 200) * piezo::BLOCK);
    const uint8_t up[3] = {0x35, 20, 50};
    uint8_t packet[6];
    makePacket(up, packet);
    packet[3] ^= 0x04;
    signal.packet(packet, 6, 300);
    signal.quiet(5000);
    int ok, bad;
    run(rx, signal, ok, bad);
    check(ok == 0 && bad == 1, "corrupted packet rejected");
  }

  {  // Noise alone never makes a packet.
    piezo::Receiver rx;
    Signal signal;
    signal.quiet((piezo::CAL_BLOCKS + 5000) * piezo::BLOCK, 20);
    int ok, bad;
    run(rx, signal, ok, bad);
    check(ok == 0, "no packet from noise");
  }

  {  // Status blocks for the Pi.
    uint8_t block[6];
    const uint8_t payload[3] = {0x11, 30, 40};
    writePiezoStatus(block, 7, payload);
    check(block[0] == 0xE1 && block[1] == 7 && block[2] == 0x11 && block[5] == (0xE1 ^ 7 ^ 0x11 ^ 30 ^ 40),
          "piezo command block");
    writePiezoDiagnostics(block, 3, 412.0f, 0.4f, 21.6f, true);
    check(block[0] == 0xE2 && block[1] == 3 && block[2] == 255 && block[3] == 0 && block[4] == 22,
          "piezo diagnostics block");
  }
  std::puts("piezo_fsk_test passed");
  return 0;
}
