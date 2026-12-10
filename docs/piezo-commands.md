# Piezo move commands

A piezo outside the submarine sends move commands through the water. A second piezo in the hull picks them up, and the submarine runs each command: a direction, for t seconds, at y% thruster strength.

## Parts

| Part | Where | Code |
| --- | --- | --- |
| Transmitter ESP32 NodeMCU, GPIO18 through 100-220 ohm to a piezo in the water | outside the tank | `arduino/piezo_transmitter` |
| Motor ESP32, piezo signal on IO32 | in the hull | `src/six_motor_i2c.cpp` with the decoder in `include/piezo_fsk.h` |
| Pi, reads the decoded commands in the motor ESP32's I2C status | in the hull | `raspberry_pi/stabilization/runtime/hal.py`, `acoustic_link.py` |
| Mission that runs the moves | Pi, controlsd `--mode remote` | `raspberry_pi/stabilization/acoustic_remote.py` |
| Bench receiver with serial output, for tuning the circuit | spare ESP32 | `arduino/piezo_receiver` |

The submarine needs no extra board. The motor firmware keeps everything it did before: motor PWM, the 1 s watchdog, the three sonars and the I2C protocol. It adds a receiver task on core 0. The task samples IO32 (ADC1 channel 4) at 100 kHz with the I2S built-in ADC and waits on its own reads, so the motor and sonar loop never waits for it. IO33 is left as an undriven input. To take the signal from IO33 instead, set `PIEZO_ADC_CHANNEL` to `ADC1_CHANNEL_5` in `src/six_motor_i2c.cpp`. If the ADC does not start, the task ends and the rest of the firmware runs as before.

The status reply grows from 32 to 44 bytes. Two 6-byte blocks follow the sonar blocks:

| Bytes | Block |
| --- | --- |
| 32-37 | `0xE1`, count of packets that passed the CRC (wraps at 256), the last payload, XOR |
| 38-43 | `0xE2`, CRC failures (wraps), peak 25 kHz and 30 kHz amplitude in ADC counts over the last second, detection threshold (0 while calibrating), XOR |

The status version byte stays at 2. Pi code that reads 32 bytes, which is every mode but remote, gets the same reply as before. Only `--mode remote` and `piezo_monitor` read 44 bytes.

Each sketch is its own PlatformIO project on `espressif32@6.12.0`, the platform the motor firmware uses, with Arduino-ESP32 core 2.0.17. The transmitter also builds on core 3.x.

```
pio run -e six-motor-i2c -t upload                 motor ESP32, from the repo root
pio run -d arduino/piezo_transmitter -t upload     transmitter
pio device monitor -d arduino/piezo_transmitter
```

## Signal

The signal is the one in the Drive sketches, with a longer payload and a CRC in place of the sum checksum:

- 100 baud. Each bit is a 5 ms tone followed by 5 ms of silence.
- A 0 is 25 kHz and a 1 is 30 kHz.
- A packet is preamble `0xAA`, sync `0xD3`, 3 payload bytes and a CRC-8 of the payload (polynomial 0x07, start 0), most significant bit first. One packet takes 480 ms.

| Payload byte | Meaning |
| --- | --- |
| 0 | high 4 bits: message counter 0-15. Low 4 bits: direction code |
| 1 | duration in tenths of a second, 1-255 (0.1-25.5 s) |
| 2 | strength, percent PWM 0-100 |

The transmitter sends each command 3 times, 300 ms apart. The copies share a counter, and the Pi runs the first copy it hears. It drops a copy with the same counter that arrives within 5 s.

## Directions

Positive force: T1 and T2 push forward, T3-T5 lift, T6 pushes to starboard.

| Code | Direction | Thrusters |
| --- | --- | --- |
| 0 | `stop` | all off. Cancels the running move |
| 1 | `forward` | T1, T2 at +y% |
| 2 | `back` | T1, T2 at -y% |
| 3 | `left` | T6 at -y% |
| 4 | `right` | T6 at +y% |
| 5 | `up` | T3-T5 hold level and push up y% of 1.4 N |
| 6 | `down` | T3-T5 hold level and push down y% of 1.0 N |
| 7 | `yaw_left` | T1 at +y%, T2 at -y% |
| 8 | `yaw_right` | T1 at -y%, T2 at +y% |

Up and down do not use equal PWM. T3 and T4 sit 0.125 m in front of the middle, and T5 sits alone 0.125 m behind it. Equal PWM on all three would pitch the nose up, so these moves use the sequence `heave` step, which holds roll and pitch level.

Strength is capped by `motor.max_percent` (50% by default, or `--max-percent`). At most `control.max_active_thrusters` run at once. The yaw pair follows `sequences/dof_check.json`: T1 is on starboard, so T1 back and T2 forward turns the nose right. On 2026-12-08 the vehicle turned the other way with the same PWM, so pass `--yaw-sign -1` as in the other runs. It swaps the yaw pair and leaves the other directions alone.

## Running it

On the Pi:

```
python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode remote --yaw-sign -1 --no-vision
```

The run arms itself and counts down 10 s (`--start-delay`). It then waits up to 10 s for the vehicle to settle and measures the gyro bias. After that it waits for commands with the thrusters off. Commands that arrive before then are dropped and counted. A new command replaces the running one. When a move's time is up, the thrusters stop and the vehicle waits for the next command. The log goes to `logs/remote-<time>.jsonl` with `remote_received`, `remote_dropped` and `remote_last` on each line. Leave out `--no-vision` to record camera video. The run ends on Ctrl-C, `stop` on the command port, `--max-seconds`, a stale IMU or a failed motor ESP32 link.

On the transmitter, type commands in `pio device monitor -d arduino/piezo_transmitter`, or in any serial monitor at 115200 baud with Newline line endings:

```
forward 3 40          forward for 3 s at 40%
up 2.5 30 5 400       up for 2.5 s at 30%, 5 copies 400 ms apart
stop                  stop now
yaw_left 1 25 dry     print the packet without sending it
```

To test without the piezo, send the same moves to the Pi over Wi-Fi with `nc <pi-address> 5005`:

```
move forward 3 40
move stop
```

## Bring-up checks

1. Flash the motor ESP32 with `src/six_motor_i2c.cpp`. Keep the transmitter quiet for 2 s after power-on while the receiver measures the noise floor.
2. On the Pi, with controlsd stopped, run `python3 -m raspberry_pi.stabilization.runtime.piezo_monitor`. It sends no motor command. Once a second it prints the packet count, CRC failures, peak tone levels and the threshold.
3. Send `forward 1 10 dry` on the transmitter to see the bytes, then send `forward 1 10`. The monitor prints `packet 11 0a 0a: remote forward 1 10`.
4. If nothing arrives, compare the peak levels with the threshold while the transmitter sends. Peaks of 255 at rest mean the input is clipping. Peaks under the threshold mean the signal is too weak. For a closer look, flash `arduino/piezo_receiver` onto a spare ESP32, or onto the motor ESP32 for that session only, and watch its serial output.
5. Run controlsd in remote mode with `--dry-run`. Each command prints `Piezo packet #n: remote ...` followed by the move it started. The log has `piezo_count`, `piezo_bad`, `piezo_peak` and `piezo_threshold` on every line.
