#!/usr/bin/env python3
"""Control six PWM+DIR H-bridges: Pi direction GPIO, ESP32 PWM over I2C."""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import platform
import queue
import re
import secrets
import signal
import subprocess
import sys
import threading
import time

# BCM DIR GPIOs, Pi motor 1 through Pi motor 6: HIGH forward, LOW reverse.
# Set from the vehicle wiring, found with dir_pin_test's guided search:
# each pin is the one that reverses the thruster that Pi motor drives
# (docs/stabilization-controls.md 8.1). Physical pins: 31, 29, 23, 37, 35, 33.
DIRECTION_PINS = (6, 5, 11, 26, 19, 13)
DIRECTION_HEADER_PINS = (31, 29, 23, 37, 35, 33)
MOTOR_COUNT = 6
PWM_GPIO_PINS = (4, 13, 12, 16, 17, 18)  # ESP32 firmware channel order.
# Confirmed wiring: logical Pi motors 1-6 use firmware PWM channels 4,5,6,1,2,3.
DEFAULT_PWM_MAP = (3, 4, 5, 0, 1, 2)
I2C_ADDRESS = 0x32
REVERSE_PAUSE = 0.5
# Firmware WATCHDOG_MS is 1000; include margin before releasing DIR on failure.
PWM_WATCHDOG_WAIT = 1.1
HEARTBEAT_INTERVAL = 0.2
ACK_TIMEOUT = 0.3
I2C_RECOVERY_ATTEMPTS = 5
I2C_RETRY_DELAY = 0.1
I2C_RETRY_MAX_DELAY = 0.5
ULTRASONIC_STALE_SECONDS = 1.0
DEPTH_MOTOR_PAIRS = ((0, 1), (2, 3), (4, 5))
DEPTH_FULL_SPEED_CM = 3.0
DEPTH_STOP_CM = 10.0
# Six-axis drive: axis label and keys, then key -> (axis, sign). Axes follow
# stabilization.manual.AXES: surge, sway, heave, roll, pitch, yaw.
DRIVE_AXIS_LABELS = (("Surge (+ forward)", "W forward, S back"),
                     ("Sway (+ right)", "D right, A left"),
                     ("Heave (+ down)", "F down, R up"),
                     ("Roll (+ right side down)", "Right / Left arrows"),
                     ("Pitch (+ nose up)", "Up / Down arrows"),
                     ("Yaw (+ nose right)", "E right, Q left"))
DRIVE_KEYS = {"w": (0, 1), "s": (0, -1), "d": (1, 1), "a": (1, -1), "f": (2, 1), "r": (2, -1),
              "Right": (3, 1), "Left": (3, -1), "Up": (4, 1), "Down": (4, -1), "e": (5, 1), "q": (5, -1)}
DRIVE_AXES = tuple(range(6))
HEADER_CHIP_LABELS = {"pinctrl-bcm2835", "pinctrl-bcm2711", "pinctrl-rp1"}
MOTOR_GPIO_PINS = sorted(DIRECTION_PINS)
# Raspberry Pi thermals, sampled off the Tk thread.
PI_TEMPERATURE_PATH = Path("/sys/class/thermal/thermal_zone0/temp")
PI_CPU_FREQ_PATH = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
PI_THROTTLED_PATH = Path("/sys/devices/platform/soc/soc:firmware/get_throttled")
PI_THERMAL_INTERVAL = 1.0
PI_THERMAL_STALE_SECONDS = 5.0
PI_TEMPERATURE_WARN_C = 70.0
# Firmware begins throttling the CPU at 80 C (Pi 4 and Pi 5).
PI_TEMPERATURE_THROTTLE_C = 80.0
# vcgencmd get_throttled bits: 0-3 active now, 16-19 occurred since boot.
PI_THROTTLE_FLAGS = ((0, "under-voltage"), (1, "ARM frequency capped"),
                     (2, "throttled"), (3, "soft temperature limit"))


def gpio_text(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return str(value).strip("\x00 \t\r\n")


def matching_gpio_names(chip):
    names = chip.get("gpio_names", {})
    return all(gpio_text(names.get(pin, "")).upper() == f"GPIO{pin}" for pin in MOTOR_GPIO_PINS)


def gpio_chip_description(chip):
    path = chip.get("path", f"/dev/gpiochip{chip['index']}")
    if "error" in chip:
        return f"{path}: cannot open/read chip metadata: {chip['error']}"
    name = gpio_text(chip.get("name", ""))
    label = gpio_text(chip.get("label", ""))
    return f"{path}: name={name!r}, label={label!r}, {chip['lines']} lines"


def scan_gpio_chips(lgpio, devices=None):
    """Inspect chip metadata without claiming GPIOs or changing their modes."""
    devices = Path("/dev").glob("gpiochip*") if devices is None else devices
    chips = []
    for device in devices:
        if not device.name.removeprefix("gpiochip").isdigit():
            continue
        chip = {"index": int(device.name[8:]), "path": str(device)}
        handle = None
        try:
            handle = lgpio.gpiochip_open(chip["index"])
            _, lines, name, label = lgpio.gpio_get_chip_info(handle)
            chip.update(lines=lines, name=gpio_text(name), label=gpio_text(label))
            chip["gpio_names"] = {}
            for pin in MOTOR_GPIO_PINS:
                if pin >= lines:
                    continue
                try:
                    _, offset, flags, line_name, consumer = lgpio.gpio_get_line_info(handle, pin)
                    chip["gpio_names"][pin] = gpio_text(line_name)
                except Exception as error:
                    chip["line_error"] = str(error)
                    break
        except Exception as error:
            chip["error"] = str(error)
        finally:
            if handle is not None:
                lgpio.gpiochip_close(handle)
        chips.append(chip)
    return sorted(chips, key=lambda chip: chip["index"])


def select_gpio_chip(chips, requested=None):
    # Explicit selection must not repeat the automatic label restriction.
    # Validate that the device exists, is accessible and contains every offset.
    if requested is not None:
        selected = next((chip for chip in chips if chip["index"] == requested), None)
        if selected is None:
            raise RuntimeError(f"/dev/gpiochip{requested} was not found. Run --diagnose.")
        if "error" in selected:
            raise RuntimeError(gpio_chip_description(selected) + "; run --diagnose.")
        if selected["lines"] <= max(MOTOR_GPIO_PINS):
            raise RuntimeError(
                f"/dev/gpiochip{requested} has only {selected['lines']} lines; "
                "motor directions require offsets through GPIO26. Run --diagnose.")
        # Reject a controller whose named lines contradict BCM GPIO numbering.
        for pin, name in selected.get("gpio_names", {}).items():
            if name and gpio_text(name).upper() != f"GPIO{pin}":
                raise RuntimeError(
                    f"/dev/gpiochip{requested} offset {pin} is {name!r}, not GPIO{pin}; "
                    "the BCM mapping is not verified. Run --diagnose.")
        return requested
    candidates = [chip for chip in chips if "error" not in chip
                  and chip["lines"] > max(MOTOR_GPIO_PINS)
                  and (gpio_text(chip["label"]) in HEADER_CHIP_LABELS or matching_gpio_names(chip))]
    # Prefer complete pin-name evidence if more than one label resembles a header.
    verified = [chip for chip in candidates if matching_gpio_names(chip)]
    if verified:
        candidates = verified
    # Compatibility symlinks can expose one controller under two device numbers.
    # Its kernel chip name is the same through both paths; prefer the lower index.
    controllers = {}
    for chip in sorted(candidates, key=lambda chip: chip["index"]):
        identity = gpio_text(chip.get("name", "")) or chip["index"]
        controllers.setdefault(identity, chip)
    candidates = list(controllers.values())
    if len(candidates) == 1:
        return candidates[0]["index"]
    raise RuntimeError(
        "Cannot identify one accessible Pi header GPIO chip. Run --diagnose; "
        "check gpio-group permissions and use --gpiochip N for the header chip.\n"
        + "\n".join(gpio_chip_description(chip) for chip in chips))


def read_motor_gpio_lines(lgpio, chip):
    handle = lgpio.gpiochip_open(chip)
    lines = []
    try:
        for motor, pin in enumerate(DIRECTION_PINS, 1):
            _, offset, flags, name, consumer = lgpio.gpio_get_line_info(handle, pin)
            consumer = gpio_text(consumer)
            lines.append(dict(motor=motor, pin=pin, offset=offset, flags=flags,
                              name=gpio_text(name), consumer=consumer,
                              used=bool(flags & 1) or bool(consumer)))
    finally:
        lgpio.gpiochip_close(handle)
    return lines


def parse_gpio_fdinfo(text):
    chip = None
    pins = []
    for line in text.splitlines():
        key, separator, value = line.partition(":")
        if not separator:
            continue
        if key == "gpio-chip":
            chip = value.strip()
        elif key == "gpio-line" and value.strip().isdigit():
            pins.append(int(value.strip()))
    return chip, pins


def gpio_process_holders(chip_name, proc_root=Path("/proc")):
    """Read Linux GPIO fdinfo; never inspect process arguments or signal PIDs."""
    holders = []
    unreadable = 0
    for process in proc_root.glob("[0-9]*"):
        try:
            descriptors = list((process / "fdinfo").iterdir())
        except PermissionError:
            unreadable += 1
            continue
        except OSError:
            continue
        for descriptor in descriptors:
            try:
                chip, pins = parse_gpio_fdinfo(descriptor.read_text())
                if chip != chip_name or not set(pins).intersection(MOTOR_GPIO_PINS):
                    continue
                name = (process / "comm").read_text().strip()
                holders.append(dict(pid=int(process.name), process=name,
                                    pins=sorted(set(pins).intersection(MOTOR_GPIO_PINS))))
            except PermissionError:
                unreadable += 1
            except OSError:
                continue
    return holders, unreadable


def gpio_boot_settings(paths=None):
    paths = (Path("/boot/firmware/config.txt"), Path("/boot/config.txt")) if paths is None else paths
    settings = []
    for path in paths:
        try:
            text = path.read_text()
        except OSError:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            content = line.split("#", 1)[0].strip()
            if content.startswith(("dtoverlay=", "dtparam=", "include ")):
                if content.startswith("include ") or any(word in content.lower()
                                                         for word in ("uart", "spi", "w1", "pwm", "gpio", "i2s")):
                    settings.append(f"{path}:{number}: {content}")
    return settings


def print_gpio_claim_details(chip_name):
    holders, unreadable = gpio_process_holders(chip_name)
    print("Processes holding motor GPIO lines (when exported by this kernel):")
    for holder in holders:
        print(f"  PID {holder['pid']} ({holder['process']}): "
              + ", ".join(f"GPIO{pin}" for pin in holder["pins"]))
    if not holders:
        print("  No readable process-specific owner found. Kernel drivers have no process PID;\n"
              "  older kernels may omit GPIO fdinfo. This does not mean the pins are free.")
    if unreadable:
        print("  Some process metadata was inaccessible. For a read-only check of other users,\n"
              "  run this script with sudo and --diagnose.")
    print("Configured boot settings to check (not proof of which drivers are active):")
    settings = gpio_boot_settings()
    for setting in settings:
        print("  " + setting)
    if not settings:
        print("  No matching settings found in the main boot config files.")
    try:
        result = subprocess.run(["pinctrl", "get", ",".join(map(str, MOTOR_GPIO_PINS))],
                                capture_output=True, text=True, timeout=3, check=False)
        if result.returncode == 0:
            print("Current pin functions (read-only pinctrl get):\n" + result.stdout.strip())
        else:
            print("pinctrl could not read pin functions: " + result.stderr.strip())
    except (OSError, subprocess.TimeoutExpired):
        print("pinctrl is unavailable; line metadata and boot settings are shown above.")


def ensure_motor_gpio_available(lgpio, chip):
    used = [line for line in read_motor_gpio_lines(lgpio, chip) if line["used"]]
    if used:
        claims = "\n".join(f"  Motor{line['motor']} GPIO{line['pin']}: "
                           + (line["consumer"] or "claimed; kernel supplied no consumer label")
                           for line in used)
        raise RuntimeError("Motor GPIOs already claimed; no direction pins were configured.\n"
                           + claims + "\nRun --diagnose for process/boot-setting clues. "
                           "Close the owning program or disable its conflicting overlay and reboot.")


def diagnose_gpio(requested=None):
    """Read-only local diagnostics; no ESP32/I2C connection is required."""
    try:
        model = Path("/proc/device-tree/model").read_text().rstrip("\x00\n")
    except OSError:
        model = "unknown (device-tree model unavailable)"
    print(f"Pi model: {model}\nKernel: {platform.release()}")
    try:
        import lgpio
    except ImportError:
        print("Install GPIO support: sudo apt install python3-lgpio python3-gpiozero")
        return 1
    chips = scan_gpio_chips(lgpio)
    if not chips:
        print("No /dev/gpiochip devices found.")
        return 1
    for chip in chips:
        print(gpio_chip_description(chip))
        if "error" in chip:
            continue
        if chip["lines"] <= max(MOTOR_GPIO_PINS):
            print("  Too few lines for the motor GPIO offsets.")
        elif matching_gpio_names(chip):
            print("  All six motor line names match BCM GPIO offsets.")
        elif gpio_text(chip["label"]) in HEADER_CHIP_LABELS:
            print("  Recognized Pi header label.")
        else:
            print("  Header not automatically verified; inspect the line names below.")
            for pin, name in chip.get("gpio_names", {}).items():
                print(f"    offset {pin}: {name!r}")
        if "line_error" in chip:
            print(f"  Cannot read line names: {chip['line_error']}")
    try:
        selected = select_gpio_chip(chips, requested)
    except RuntimeError as error:
        print(error)
        return 1
    print(f"Header GPIO chip: /dev/gpiochip{selected}")
    lines = read_motor_gpio_lines(lgpio, selected)
    for line in lines:
        state = "CLAIMED" if line["used"] else "unclaimed"
        owner = repr(line["consumer"]) if line["consumer"] else "<not supplied by kernel>"
        print(f"  Motor{line['motor']} GPIO{line['pin']}: line {line['offset']} ({line['name']}), "
              f"{state}, consumer={owner}, flags=0x{line['flags']:x}")
    used = [line for line in lines if line["used"]]
    if used:
        print("Claimed motor pins: " + ", ".join(f"GPIO{line['pin']}" for line in used))
        selected_chip = next(chip for chip in chips if chip["index"] == selected)
        print_gpio_claim_details(gpio_text(selected_chip.get("name", "")) or f"gpiochip{selected}")
    print("If a motor pin is owned by SPI, disable SPI in raspi-config and reboot.\n"
          "Also check old UART3/5 overlays: they overlap DIR GPIO5 and GPIO13 on Pi 4.\n"
          "Close other motor programs.\n"
          "For permissions: sudo usermod -aG gpio,i2c \"$USER\", then log out and back in.")
    return 1 if used else 0


def make_gpio_factory(requested=None):
    try:
        import lgpio
        from gpiozero.pins.lgpio import LGPIOFactory
    except ImportError as error:
        raise RuntimeError("Install GPIO support: sudo apt install python3-lgpio python3-gpiozero") from error
    chip = select_gpio_chip(scan_gpio_chips(lgpio), requested)
    ensure_motor_gpio_available(lgpio, chip)
    print(f"Using header GPIO chip /dev/gpiochip{chip} (BCM numbering).")
    if requested is not None:
        print("Explicit chip selection: verify this device is the 40-pin header controller.")
    return LGPIOFactory(chip=chip)


def make_output_factory(pin_factory, output_type):
    def output(pin, initial_value=False):
        try:
            return output_type(pin, initial_value=initial_value, pin_factory=pin_factory)
        except Exception as error:
            motor = DIRECTION_PINS.index(pin) + 1
            raise RuntimeError(
                f"Cannot initialize Motor{motor} GPIO{pin} on gpiochip{pin_factory.chip}: {error}. "
                "Run --diagnose; check SPI/1-Wire overlays, other GPIO programs, "
                "permissions, and installed gpiozero/lgpio versions.") from error
    return output


def checksum(data):
    result = 0
    for value in data:
        result ^= value
    return result


def parse_pwm_map(value):
    """CLI channel numbers are 1-based, in Pi direction-motor order."""
    try:
        channels = tuple(int(channel.strip()) - 1 for channel in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use six comma-separated channel numbers, 1 through 6.") from error
    if sorted(channels) != list(range(MOTOR_COUNT)):
        raise argparse.ArgumentTypeError("--pwm-map must contain each channel 1 through 6 exactly once.")
    return channels


def parse_status_v2_ranges(status, received_at, previous=(None, None, None)):
    """Six-byte v2 sonar blocks: magic, sequence and state, mm, age in 10 ms, XOR.

    Returns (measured_at, state, mm) per sensor, keeping the previous value
    for a block that fails its checksum.
    """
    samples = list(previous)
    for sensor in range(3):
        block = status[14 + sensor * 6:20 + sensor * 6]
        if len(block) != 6 or block[0] != 0xD1 + sensor or block[5] != checksum(block[:5]):
            continue
        state = block[1] & 3
        mm = int.from_bytes(block[2:4], "little")
        if block[4] == 255:
            samples[sensor] = None
        elif state != 1 or 20 <= mm <= 3000:
            samples[sensor] = (received_at - block[4] * 0.01, state, mm)
    return samples


class I2CPwm:
    """Raw I2C frames; no SMBus register or length bytes are added."""

    def __init__(self, bus, message_factory, address=I2C_ADDRESS, channel_map=DEFAULT_PWM_MAP):
        channel_map = tuple(channel_map)
        if (any(type(channel) is not int for channel in channel_map)
                or sorted(channel_map) != list(range(MOTOR_COUNT))):
            raise ValueError("PWM channel map must be a permutation of zero-based channels 0 through 5")
        self.bus = bus
        self.message = message_factory
        self.address = address
        self.channel_map = channel_map
        self.sequence = secrets.randbits(32)
        # Atomic tuple of (receipt time, sensor state, millimeters), updated
        # only by acknowledged motor transactions. Tk never touches the bus.
        self.ultrasonic_samples = (None, None, None)

    @property
    def ultrasonic_sample(self):
        return self.ultrasonic_samples[0]

    def set_percentages(self, values):
        values = tuple(values)
        if len(values) != MOTOR_COUNT or any(
                type(v) is not int or not 0 <= v <= 100 for v in values):
            raise ValueError("PWM needs six integer percentages from 0 to 100")
        # Direction GPIOs and GUI stay in logical motor order. Only PWM wire
        # magnitudes are reordered; acknowledgements must match that order too.
        wire_values = [0] * MOTOR_COUNT
        for motor, channel in enumerate(self.channel_map):
            wire_values[channel] = values[motor]
        values = tuple(wire_values)
        self.sequence = (self.sequence + 1) & 0xFFFFFFFF
        sequence = self.sequence.to_bytes(4, "little")
        frame = bytes((0xA5, 1)) + sequence + bytes(values)
        self.bus.i2c_rdwr(self.message.write(self.address, frame + bytes((checksum(frame),))))
        deadline = time.monotonic() + ACK_TIMEOUT
        while time.monotonic() < deadline:
            # Separate write/read transactions give the ESP32 callback time to
            # apply all six channels. Its first read may contain old status.
            time.sleep(0.005)
            # 32 bytes covers status v2; v1 firmware sends 29 and pads the rest.
            reply = self.message.read(self.address, 32)
            self.bus.i2c_rdwr(reply)
            status = bytes(reply)
            if (len(status) >= 14 and status[0] == 0x5A and status[1] in (1, 2)
                    and status[2:6] == sequence and status[6] == 0
                    and status[7:13] == bytes(values)
                    and status[13] == checksum(status[:13])):
                samples = list(self.ultrasonic_samples)
                received_at = time.monotonic()
                if status[1] == 2:
                    self.ultrasonic_samples = tuple(parse_status_v2_ranges(status, received_at, samples))
                    return
                for sensor, offset, magic, check_start in ((0, 14, 0xD1, 0),
                                                          (1, 19, 0xD2, 19),
                                                          (2, 24, 0xD3, 24)):
                    if (len(status) >= offset + 5 and status[offset] == magic
                            and status[offset + 1] in (0, 1, 2, 3)
                            and status[offset + 4] == checksum(status[check_start:offset + 4])):
                        state = status[offset + 1]
                        mm = int.from_bytes(status[offset + 2:offset + 4], "little")
                        if state != 1 or 20 <= mm <= 3000:
                            samples[sensor] = (received_at, state, mm)
                self.ultrasonic_samples = tuple(samples)
                return
        raise OSError("ESP32 did not acknowledge applied PWM; check I2C/firmware")


@dataclass(frozen=True)
class DepthControl:
    """Each pair scales from its maximum speed to zero over its distance range."""

    pair_speeds: tuple = (100, 100, 100)
    min_distances_cm: tuple = (DEPTH_FULL_SPEED_CM,) * 3
    max_distances_cm: tuple = (DEPTH_STOP_CM,) * 3

    def __post_init__(self):
        if (len(self.pair_speeds) != 3 or any(
                type(value) is not int or not -100 <= value <= 100
                for value in self.pair_speeds)):
            raise ValueError("Use three integer pair speeds from -100 to 100.")
        for distances in (self.min_distances_cm, self.max_distances_cm):
            if len(distances) != 3 or any(
                    type(value) not in (int, float) or not math.isfinite(value)
                    or not 2 <= value <= 300 for value in distances):
                raise ValueError("Use three finite distances from 2 to 300 cm for each limit.")
        if any(low >= high for low, high in zip(self.min_distances_cm, self.max_distances_cm)):
            raise ValueError("Each minimum distance must be less than its maximum distance.")

    def speeds(self, samples, now):
        values = [0] * MOTOR_COUNT
        for sensor, pair in enumerate(DEPTH_MOTOR_PAIRS):
            sample = samples[sensor] if sensor < len(samples) else None
            if sample is None:
                continue
            at, state, mm = sample
            if state != 1 or not 0 <= now - at <= ULTRASONIC_STALE_SECONDS or not 20 <= mm <= 3000:
                continue
            low, high = self.min_distances_cm[sensor], self.max_distances_cm[sensor]
            fraction = max(0.0, min(1.0, (high - mm / 10) / (high - low)))
            speed = round(self.pair_speeds[sensor] * fraction)
            for motor in pair:
                values[motor] = speed
        return tuple(values)


class MotorController:
    """Serialize direction changes and heartbeat writes for all six motors."""

    def __init__(self, pwm, output_factory, start_heartbeat=True, imu=None, trace=False):
        self.pwm = pwm
        self.imu = imu
        self.outputs = []
        self.speeds = (0,) * MOTOR_COUNT
        self.last_directions = [0] * MOTOR_COUNT
        self.stopped_at = [0.0] * MOTOR_COUNT
        self.fault = None
        self.recovering = False
        self.link_notice = ""
        self.depth_control = None
        self.lock = threading.RLock()
        self.done = threading.Event()
        self.worker = None
        self.closed = False
        self.trace = trace
        self.last_pwm_ack_at = None
        self.output_sample = None
        self.last_trace_at = float("-inf")
        self.last_trace_state = None
        try:
            # LOW selects reverse: acknowledge zero PWM before claiming DIR.
            self._write_pwm(self.speeds)
            for pin in DIRECTION_PINS:
                self.outputs.append(output_factory(pin, initial_value=False))
            self._record_outputs()
            if start_heartbeat:
                self.worker = threading.Thread(target=self._heartbeat, daemon=True)
                self.worker.start()
        except BaseException:
            self.done.set()
            if self.worker is not None and self.worker.is_alive():
                self.worker.join()
            for output in self.outputs:
                try:
                    output.off()
                except Exception:
                    pass
                try:
                    output.close()
                except Exception:
                    pass
            raise

    def _direction_off(self):
        for output in self.outputs:
            output.off()

    @property
    def ultrasonic_sample(self):
        return self.pwm.ultrasonic_sample

    @property
    def ultrasonic_samples(self):
        return self.pwm.ultrasonic_samples

    def _record_outputs(self):
        """Cache actual direction readback on the hardware worker, never Tk."""
        try:
            directions = tuple(int(bool(output.value)) for output in self.outputs)
            error = ""
        except Exception as read_error:
            directions = None
            error = str(read_error)
        self.output_sample = (self.speeds, directions, error)
        now = time.monotonic()
        mode = "auto" if self.depth_control is not None else "manual"
        state = (mode, self.output_sample, self.recovering, self.fault is not None)
        if self.trace and (state != self.last_trace_state or now - self.last_trace_at >= 1):
            pins = (" ".join(str(direction) for direction in directions)
                    if directions is not None else f"read error: {error}")
            age = (f"{now - self.last_pwm_ack_at:.2f}s" if self.last_pwm_ack_at is not None else "none")
            print(f"Motors {mode}: applied={self.speeds}; GPIO DIR={pins}; "
                  f"PWM ack age={age}; recovering={self.recovering}; fault={self.fault}",
                  file=sys.stderr, flush=True)
            self.last_trace_at = now
            self.last_trace_state = state

    def _write_pwm(self, values):
        """Return False if recovery stopped an interrupted motion command."""
        try:
            self.pwm.set_percentages(values)
        except OSError as error:
            self._recover_link(error)
            return False
        self.last_pwm_ack_at = time.monotonic()
        return True

    def _recover_link(self, error):
        # A write may have reached the ESP32 even if its acknowledgement was
        # lost. Hold DIR steady and retry ONLY all-zero frames. LOW is reverse,
        # so changing DIR before PWM is disabled could reverse a running motor.
        # This also rearms an ESP32 that rebooted or tripped its watchdog.
        self.recovering = True
        now = time.monotonic()
        self.stopped_at = [now] * MOTOR_COUNT
        self.speeds = (0,) * MOTOR_COUNT
        self.last_pwm_ack_at = None
        self.pwm.ultrasonic_samples = (None, None, None)
        self._record_outputs()
        print(f"\nI2C interrupted; requesting zero PWM, retrying: {error}", file=sys.stderr)
        try:
            for attempt in range(I2C_RECOVERY_ATTEMPTS):
                self.link_notice = (f"I2C reconnecting ({attempt + 1}/{I2C_RECOVERY_ATTEMPTS}); "
                                    "requesting zero PWM.")
                time.sleep(min(I2C_RETRY_DELAY * 2 ** attempt, I2C_RETRY_MAX_DELAY))
                try:
                    self.pwm.set_percentages(self.speeds)
                except OSError as retry_error:
                    error = retry_error
                else:
                    self.last_pwm_ack_at = time.monotonic()
                    self.stopped_at = [self.last_pwm_ack_at] * MOTOR_COUNT
                    self._direction_off()
                    self._record_outputs()
                    self.link_notice = "I2C recovered; all motors stopped."
                    print(self.link_notice, file=sys.stderr)
                    return
            failure = OSError(f"I2C recovery failed after {I2C_RECOVERY_ATTEMPTS} retries: {error}")
            self._fail(failure)
            raise failure from error
        finally:
            self.recovering = False

    def _fail(self, error):
        # Latch the error so a background heartbeat can never restart motion.
        self.fault = error
        self.depth_control = None
        self.done.set()
        self.speeds = (0,) * MOTOR_COUNT
        try:
            self.pwm.set_percentages(self.speeds)
        except OSError:
            # No more writes until the firmware watchdog has disabled PWM.
            time.sleep(PWM_WATCHDOG_WAIT)
        self._direction_off()
        self._record_outputs()

    def _heartbeat(self):
        while not self.done.wait(HEARTBEAT_INTERVAL):
            with self.lock:
                if self.done.is_set():
                    return
                try:
                    if not self._write_pwm(tuple(abs(v) for v in self.speeds)):
                        continue  # Recovered at zero; defer automatic control to the next heartbeat.
                    if self.depth_control is not None:
                        self._update_depth_control()
                    self._record_outputs()
                    if self.imu is not None:
                        # Same worker and controller lock as PWM writes: no bus
                        # transactions from Tk, and one IMU component per cycle.
                        self.imu.poll_next()
                except Exception as error:
                    # Unexpected GPIO/IMU errors must not silently kill this
                    # thread and leave the GUI showing a frozen nonzero speed.
                    if self.fault is None:
                        self._fail(error)
                    print(f"\nMotor worker failed; PWM stopped: {error}", file=sys.stderr)
                    return

    def enable_depth_control(self, settings):
        if not isinstance(settings, DepthControl):
            raise ValueError("Provide DepthControl settings")
        with self.lock:
            self.set_speeds((0,) * MOTOR_COUNT)
            self.depth_control = settings

    def _update_depth_control(self):
        # Called under the controller lock after receiving fresh telemetry.
        # Coast over successive heartbeats instead of sleeping on a reversal,
        # so sensors continue updating and STOP can acquire the lock promptly.
        now = time.monotonic()
        requested = self.depth_control.speeds(self.ultrasonic_samples, now)
        values = list(requested)
        for motor, value in enumerate(values):
            direction = (value > 0) - (value < 0)
            if direction and self.last_directions[motor] not in (0, direction):
                if self.speeds[motor] or now - self.stopped_at[motor] < REVERSE_PAUSE:
                    values[motor] = 0
        values = tuple(values)
        if values != self.speeds:
            if self._set_speeds(values):
                self.link_notice = ""

    def set_speeds(self, values):
        """A manual command also exits automatic depth control."""
        with self.lock:
            self.link_notice = ""
            self._set_speeds(values)
            self.depth_control = None

    def _set_speeds(self, values):
        """Set all six signed percentages; unchanged motors keep running."""
        values = tuple(values)
        if len(values) != MOTOR_COUNT or any(
                type(v) is not int or not -100 <= v <= 100 for v in values):
            raise ValueError("Provide six integer speeds from -100 to 100")
        with self.lock:
            if self.fault is not None or self.done.is_set():
                raise OSError("Controller stopped; restart it before commanding motion")
            directions = tuple((v > 0) - (v < 0) for v in values)
            current = tuple((v > 0) - (v < 0) for v in self.speeds)
            changed = [i for i in range(MOTOR_COUNT) if directions[i] != current[i]]
            try:
                if changed:
                    gated = tuple(0 if i in changed else abs(v) for i, v in enumerate(self.speeds))
                    # Confirm affected PWM outputs are zero before touching DIR.
                    if not self._write_pwm(gated):
                        return False
                    now = time.monotonic()
                    for i in changed:
                        if self.speeds[i] != 0:
                            self.stopped_at[i] = now
                        self.outputs[i].off()
                    pause = max((REVERSE_PAUSE - (now - self.stopped_at[i])
                                 for i in changed if directions[i] and self.last_directions[i]
                                 and directions[i] != self.last_directions[i]), default=0)
                    if pause > 0:
                        time.sleep(pause)
                    for i in changed:
                        if directions[i] > 0:
                            self.outputs[i].on()
                # A nonzero frame may be applied even when its acknowledgement
                # fails. Remember its direction before sending it so recovery
                # still enforces the coast interval on the next reversal.
                for i, direction in enumerate(directions):
                    if direction:
                        self.last_directions[i] = direction
                if not self._write_pwm(tuple(abs(v) for v in values)):
                    return False
                self.speeds = values
                self._record_outputs()
                return True
            except BaseException as error:
                if self.fault is None:
                    self._fail(error)
                raise

    def set_motor(self, motor, speed):
        if type(motor) is not int or not 1 <= motor <= MOTOR_COUNT:
            raise ValueError("Motor number must be 1 through 6")
        with self.lock:
            values = list(self.speeds)
            values[motor - 1] = speed
            self.set_speeds(values)

    def close(self):
        self.done.set()
        if self.worker is not None:
            self.worker.join()
        with self.lock:
            self.depth_control = None
            if self.closed:
                return
            try:
                self._write_pwm((0,) * MOTOR_COUNT)
            except BaseException as error:
                # An interrupted retry must not release DIR while PWM may run.
                if self.fault is None:
                    self._fail(error)
                raise
            finally:
                self._direction_off()
                self.speeds = (0,) * MOTOR_COUNT
                for output in self.outputs:
                    output.close()
                self.closed = True

HELP = """m 60                  all six motors forward at 60%
m -60                 all six motors reverse at 60%
m 1 60                Motor1 at 60%; keep the other five settings
m 60 -60 40 40 0 75    individual speeds for Motors 1 through 6
s                     stop all six motors (zero PWM)
help                  show commands
q                     stop and quit"""


def parse_command(text):
    words = text.strip().lower().split()
    if words in (["s"], ["help"], ["q"], ["quit"], ["exit"]):
        return words[0], ()
    if not words or words[0] != "m":
        return None
    try:
        values = tuple(int(word) for word in words[1:])
    except ValueError:
        return None
    if len(values) == 2:
        if 1 <= values[0] <= MOTOR_COUNT and -100 <= values[1] <= 100:
            return "motor", values
    elif len(values) in (1, MOTOR_COUNT) and all(-100 <= v <= 100 for v in values):
        return "all", values * MOTOR_COUNT if len(values) == 1 else values
    return None


def interrupted(signum, frame):
    raise KeyboardInterrupt


@dataclass(frozen=True)
class PiThermalReading:
    at: float
    temperature_c: float = None
    cpu_mhz: float = None
    throttled: int = None
    error: str = ""


def read_pi_throttled(path=PI_THROTTLED_PATH, run=subprocess.run):
    """Firmware throttle bits from sysfs, falling back to vcgencmd; None if unavailable."""
    try:
        return int(path.read_text().strip(), 16)
    except (OSError, ValueError):
        pass
    try:
        result = run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=1)
        return int(result.stdout.strip().split("=", 1)[1], 16)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def read_pi_thermals(temperature_path=PI_TEMPERATURE_PATH, freq_path=PI_CPU_FREQ_PATH,
                     throttled_path=PI_THROTTLED_PATH, run=subprocess.run, clock=time.monotonic):
    try:
        temperature = int(temperature_path.read_text().strip()) / 1000
    except (OSError, ValueError) as error:
        return PiThermalReading(clock(), error=f"no CPU temperature ({error})")
    try:
        cpu_mhz = int(freq_path.read_text().strip()) / 1000
    except (OSError, ValueError):
        cpu_mhz = None
    return PiThermalReading(clock(), temperature, cpu_mhz, read_pi_throttled(throttled_path, run))


def pi_thermal_text(reading, now):
    """Return (temperature line, throttle line, severity) for display."""
    if reading is None:
        return "CPU temperature: waiting for first reading...", "Throttling: waiting...", "normal"
    if reading.error:
        return f"CPU temperature: unavailable ({reading.error})", "Throttling: unavailable", "normal"
    if now - reading.at > PI_THERMAL_STALE_SECONDS:
        return "CPU temperature: stale (no recent reading)", "Throttling: stale", "normal"
    temperature = reading.temperature_c
    freq = f" at {reading.cpu_mhz:.0f} MHz" if reading.cpu_mhz is not None else ""
    if temperature >= PI_TEMPERATURE_THROTTLE_C:
        severity, note = "critical", " - firmware throttling range"
    elif temperature >= PI_TEMPERATURE_WARN_C:
        severity, note = "warning", " - hot"
    else:
        severity, note = "normal", ""
    temperature_text = f"CPU temperature: {temperature:.1f} C{freq}{note}"
    if reading.throttled is None:
        return temperature_text, "Throttling: unknown (vcgencmd unavailable)", severity
    now_flags = [name for bit, name in PI_THROTTLE_FLAGS if reading.throttled & (1 << bit)]
    past_flags = [name for bit, name in PI_THROTTLE_FLAGS
                  if reading.throttled & (1 << (bit + 16)) and name not in now_flags]
    if now_flags:
        throttle_text = "Throttling NOW: " + ", ".join(now_flags)
        severity = "critical"
    else:
        throttle_text = "Throttling: none"
    if past_flags:
        throttle_text += "; since boot: " + ", ".join(past_flags)
        if severity == "normal":
            severity = "warning"
    return temperature_text, throttle_text, severity


PIN_LEVEL_INTERVAL = 0.3
PINCTRL_LINE = re.compile(r"^\s*(\d+):\s*(\S+).*?\|\s*(hi|lo)\b")


def parse_pinctrl_levels(text):
    """{gpio: (function, level)} from `pinctrl get` lines such as
    '6: op -- pn | hi // GPIO6 = output'. Function op is output, ip input."""
    levels = {}
    for line in text.splitlines():
        match = PINCTRL_LINE.match(line)
        if match:
            levels[int(match.group(1))] = (match.group(2), match.group(3))
    return levels


def read_pin_levels(pins=DIRECTION_PINS):
    """Measured pad levels, read back from the pins themselves rather than
    from what the program last set."""
    result = subprocess.run(["pinctrl", "get", ",".join(map(str, pins))],
                            capture_output=True, text=True, timeout=2)
    if result.returncode != 0:
        raise OSError(result.stderr.strip() or "pinctrl failed")
    return parse_pinctrl_levels(result.stdout)


class PinLevelMonitor:
    """Reads the direction pins in a daemon thread; the GUI reads only the cached value.

    latest is (levels or None, error text)."""

    def __init__(self, reader=read_pin_levels, interval=PIN_LEVEL_INTERVAL):
        self.reader, self.interval = reader, interval
        self.latest = None
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            try:
                self.latest = (self.reader(), "")
            except FileNotFoundError:
                self.latest = (None, "pinctrl is not installed")
                return
            except Exception as error:
                self.latest = (None, str(error))
            if self.done.wait(self.interval):
                return

    def close(self):
        self.done.set()
        self.thread.join(timeout=2)


class PiThermalMonitor:
    """Samples Pi thermals in a daemon thread; the GUI reads only the cached value."""

    def __init__(self, reader=read_pi_thermals, interval=PI_THERMAL_INTERVAL):
        self.reader, self.interval = reader, interval
        self.latest = None
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            try:
                self.latest = self.reader()
            except Exception as error:
                self.latest = PiThermalReading(time.monotonic(), error=str(error))
            if self.done.wait(self.interval):
                return

    def close(self):
        self.done.set()
        self.thread.join(timeout=2)


class MotorGui:
    """Small optional Tk interface; hardware requests never block Tk callbacks."""

    def __init__(self, root, controller, camera=None, thermals=None, mixer=None, drive_notice=None,
                 pin_levels=None):
        import tkinter as tk
        from tkinter import ttk

        self.root = root
        self.controller = controller
        self.camera = camera
        self.thermals = thermals
        self.pin_levels = pin_levels
        self.camera_image = None
        self.camera_seen = None
        self.results = queue.Queue()
        self.worker = None
        self.busy = False
        self.stop_requested = False
        self.closing = False
        self.shutdown_requested = threading.Event()
        self.controls = []
        self.auto_enabled = tk.BooleanVar(root, value=False)
        self.depth_speeds = [tk.StringVar(root, value="100") for _ in DEPTH_MOTOR_PAIRS]
        self.depth_min_distances = [tk.StringVar(root, value=f"{DEPTH_FULL_SPEED_CM:g}")
                                    for _ in DEPTH_MOTOR_PAIRS]
        self.depth_max_distances = [tk.StringVar(root, value=f"{DEPTH_STOP_CM:g}")
                                    for _ in DEPTH_MOTOR_PAIRS]
        self.values = [tk.StringVar(root, value="0") for _ in range(MOTOR_COUNT)]
        self.group_value = tk.StringVar(root, value="0")
        self.applied = [tk.StringVar(root, value="0%") for _ in range(MOTOR_COUNT)]
        self.status = tk.StringVar(root, value="Ready. All motors stopped.")
        self.output_status = tk.StringVar(root, value="Output feedback: waiting for motor controller...")
        self.distances = [tk.StringVar(root, value=f"Ultrasonic {sensor + 1}: waiting for ESP32...")
                          for sensor in range(3)]
        self.distance = self.distances[0]
        self.imu_values = {group: tk.StringVar(root, value=f"{label}: waiting for IMU...")
                           for group, label in (("accel", "Acceleration"),
                                                ("gyro", "Rotation rate"),
                                                ("mag", "Magnetic field"),
                                                ("barometer", "Temperature / pressure"))}
        self.imu_tilt = tk.StringVar(root, value="Tilt: waiting for acceleration...")
        self.pi_temperature = tk.StringVar(root, value="CPU temperature: waiting for first reading...")
        self.pi_throttle = tk.StringVar(root, value="Throttling: waiting...")
        root.title("Six motor control and Testudo camera")
        root.minsize(920, 450)
        shell = ttk.Frame(root)
        shell.grid(sticky="nsew")
        shell.columnconfigure(0, weight=1)
        shell.rowconfigure(1, weight=1)
        toolbar = ttk.Frame(shell, padding=(16, 8))
        toolbar.grid(row=0, column=0, sticky="ew")
        tk.Button(toolbar, text="STOP ALL MOTORS", command=self.stop, bg="#b42318", fg="white",
                  activebackground="#8f1c13", activeforeground="white", padx=16).pack(side="left")
        ttk.Label(toolbar, textvariable=self.status, wraplength=650).pack(side="left", padx=12)
        self.tabs = ttk.Notebook(shell)
        self.tabs.grid(row=1, column=0, sticky="nsew")
        frame = ttk.Frame(self.tabs, padding=16)
        self.tabs.add(frame, text="Motors and sensors")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)
        ttk.Label(frame, text="Six motor control", font=("TkDefaultFont", 16, "bold")).grid(
            row=0, column=0, columnspan=4, sticky="w")
        ttk.Label(frame, text="Set signed speeds, then Apply. Negative = reverse; zero = stop.").grid(
            row=1, column=0, columnspan=4, sticky="w", pady=(4, 12))
        ttk.Label(frame, text="Motor").grid(row=2, column=0, sticky="w")
        ttk.Label(frame, text="Speed (%)").grid(row=2, column=1)
        ttk.Label(frame, text="Last applied").grid(row=2, column=3)

        def speed_widgets(row, value):
            scale = tk.Scale(frame, from_=-100, to=100, resolution=1, orient="horizontal",
                             showvalue=False, highlightthickness=0,
                             command=lambda position: value.set(str(int(float(position)))))
            # Separate the editable text from Tk's numeric scale variable so
            # incomplete/invalid text is handled by Apply, without Tcl errors.
            def sync_scale(*args):
                try:
                    speed = int(value.get())
                except ValueError:
                    return
                if -100 <= speed <= 100:
                    scale.set(speed)

            value.trace_add("write", sync_scale)
            scale.grid(row=row, column=1, sticky="ew", padx=10)
            entry = ttk.Spinbox(frame, from_=-100, to=100, textvariable=value, width=6)
            entry.grid(row=row, column=2, padx=(0, 14), pady=5)
            self.controls.extend((scale, entry))

        for motor, value in enumerate(self.values):
            row = motor + 3
            ttk.Label(frame, text=f"Motor {motor + 1}").grid(row=row, column=0, sticky="w")
            speed_widgets(row, value)
            ttk.Label(frame, textvariable=self.applied[motor], width=9, anchor="center").grid(
                row=row, column=3)
        ttk.Separator(frame).grid(row=9, column=0, columnspan=4, sticky="ew", pady=10)
        ttk.Label(frame, text="All motors").grid(row=10, column=0, sticky="w")
        speed_widgets(10, self.group_value)
        copy_button = ttk.Button(frame, text="Copy to six", command=self.copy_group)
        copy_button.grid(row=10, column=3)
        self.controls.append(copy_button)
        buttons = ttk.Frame(frame)
        buttons.grid(row=11, column=0, columnspan=4, sticky="ew", pady=(12, 8))
        apply_button = ttk.Button(buttons, text="Apply six speeds", command=self.apply)
        apply_button.pack(side="left")
        self.controls.append(apply_button)
        tk.Button(buttons, text="STOP ALL", command=self.stop, bg="#b42318", fg="white",
                  activebackground="#8f1c13", activeforeground="white", padx=16).pack(
                      side="left", padx=12)
        ttk.Button(buttons, text="Close", command=self.close).pack(side="right")
        ttk.Label(frame, textvariable=self.status, wraplength=580).grid(
            row=12, column=0, columnspan=4, sticky="w", pady=6)
        for sensor, variable in enumerate(self.distances):
            ttk.Label(frame, textvariable=variable, font=("TkDefaultFont", 14),
                      wraplength=580).grid(
                row=13 + sensor, column=0, columnspan=4, sticky="w", pady=6)
        ttk.Label(frame, textvariable=self.output_status, wraplength=580).grid(
            row=16, column=0, columnspan=4, sticky="w", pady=(6, 0))
        self._build_signal_table(tk, ttk, frame, row=17)
        auto_frame = ttk.LabelFrame(frame, text="Automatic depth control", padding=8)
        auto_frame.grid(row=2, column=4, rowspan=10, sticky="new", padx=(18, 0))
        self.auto_toggle = ttk.Checkbutton(auto_frame, text="Enable automatic control",
                                           variable=self.auto_enabled, command=self.toggle_auto)
        self.auto_toggle.grid(row=0, column=0, columnspan=4, sticky="w")
        for column, label in enumerate(("Sensor / motors", "Min (cm)", "Max (cm)", "Max speed (%)")):
            ttk.Label(auto_frame, text=label).grid(row=1, column=column, sticky="w", padx=4)
        for sensor, pair in enumerate(DEPTH_MOTOR_PAIRS):
            ttk.Label(auto_frame, text=f"Ultrasonic {sensor + 1} / {pair[0] + 1}, {pair[1] + 1}").grid(
                row=sensor + 2, column=0, sticky="w", padx=4)
            for column, variable, low, high, step in (
                    (1, self.depth_min_distances[sensor], 2, 300, 0.1),
                    (2, self.depth_max_distances[sensor], 2, 300, 0.1),
                    (3, self.depth_speeds[sensor], -100, 100, 1)):
                entry = ttk.Spinbox(auto_frame, from_=low, to=high, increment=step,
                                    textvariable=variable, width=7)
                entry.grid(row=sensor + 2, column=column, padx=4, pady=2)
                self.controls.append(entry)
        ttk.Label(auto_frame, text="At or below min distance = max speed; at or above max distance = 0%. "
                  "Speed decreases linearly between them. Negative max speed = reverse. "
                  "Set limits before enabling. No good reading = pair stopped.",
                  wraplength=420).grid(row=5, column=0, columnspan=4, sticky="w", pady=(4, 0))
        imu_frame = ttk.LabelFrame(frame, text="SEN0140 V2 IMU", padding=8)
        imu_frame.grid(row=12, column=4, rowspan=4, sticky="new", padx=(18, 0), pady=(8, 0))
        for row, variable in enumerate((*self.imu_values.values(), self.imu_tilt)):
            ttk.Label(imu_frame, textvariable=variable, wraplength=330).grid(
                row=row, column=0, sticky="w", pady=2)
        thermal_frame = ttk.LabelFrame(frame, text="Raspberry Pi thermals", padding=8)
        thermal_frame.grid(row=16, column=4, rowspan=2, sticky="new", padx=(18, 0), pady=(8, 0))
        self.pi_temperature_label = tk.Label(thermal_frame, textvariable=self.pi_temperature,
                                             wraplength=330, justify="left", anchor="w")
        self.pi_temperature_label.grid(row=0, column=0, sticky="w", pady=2)
        self.pi_temperature_fg = self.pi_temperature_label.cget("fg")
        ttk.Label(thermal_frame, textvariable=self.pi_throttle, wraplength=330).grid(
            row=1, column=0, sticky="w", pady=2)
        self._build_drive_tab(tk, ttk, mixer, drive_notice)
        camera_frame = ttk.Frame(self.tabs, padding=16)
        self.tabs.add(camera_frame, text="Testudo camera")
        self.camera_tab = camera_frame
        self.camera_status = tk.StringVar(root, value="Camera disabled (--no-camera)." if camera is None
                                         else "Camera ready to start.")
        ttk.Label(camera_frame, text="Testudo detection", font=("TkDefaultFont", 16, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(camera_frame, textvariable=self.camera_status, wraplength=820).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=8)
        self.camera_preview = ttk.Label(camera_frame, text="Waiting for camera...", anchor="center")
        self.camera_preview.grid(row=2, column=0, columnspan=2, sticky="nsew", pady=8)
        camera_frame.columnconfigure(0, weight=1)
        camera_frame.rowconfigure(2, weight=1)
        camera_buttons = ttk.Frame(camera_frame)
        camera_buttons.grid(row=3, column=0, sticky="w")
        self.camera_start = ttk.Button(camera_buttons, text="Start camera", command=self.start_camera)
        self.camera_start.pack(side="left")
        self.camera_stop = ttk.Button(camera_buttons, text="Stop camera", command=self.stop_camera)
        self.camera_stop.pack(side="left", padx=8)
        if camera is None:
            self.camera_start.configure(state="disabled")
        self.camera_stop.configure(state="disabled")
        ttk.Label(camera_frame, text="Detection shows Testudo boxes and confidence. "
                  "It does not command motors. STOP ALL MOTORS remains available on either tab.",
                  wraplength=820).grid(row=4, column=0, columnspan=2, sticky="w", pady=12)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda event: self.stop())
        root.bind("<KeyPress>", self.drive_key_down, add="+")
        root.bind("<KeyRelease>", self.drive_key_up, add="+")
        root.bind("<FocusOut>", lambda event: self.clear_drive_keys(), add="+")
        root.after(50, self.poll)
        if camera is not None:
            root.after(0, self.start_camera)

    def _build_drive_tab(self, tk, ttk, mixer, notice):
        self.mixer = mixer
        self.drive_enabled = tk.BooleanVar(self.root, value=False)
        self.axis_values = [tk.IntVar(self.root, value=0) for _ in DRIVE_AXES]
        self.drive_power = tk.IntVar(self.root, value=100)
        self.key_strength = tk.IntVar(self.root, value=50)
        self.drive_output = tk.StringVar(self.root, value="Motors 1-6: stopped")
        self.held_keys = set()
        self.release_jobs = {}
        frame = ttk.Frame(self.tabs, padding=16)
        self.tabs.add(frame, text="Six-axis drive")
        frame.columnconfigure(1, weight=1)
        ttk.Label(frame, text="Six-axis drive", font=("TkDefaultFont", 16, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w")
        if mixer is None:
            text = notice or "Start with --params motors.json (a verified motor map) to drive by axis."
        else:
            text = ("Each axis mixes all six thrusters from the motor layout. Sliders hold a demand; "
                    "keys add one while held. Space, Escape or STOP ALL stops and turns drive off.")
        ttk.Label(frame, text=text, wraplength=820).grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 12))
        self.drive_toggle = ttk.Checkbutton(frame, text="Enable six-axis drive", variable=self.drive_enabled,
                                            command=self.toggle_drive,
                                            state="normal" if mixer is not None else "disabled")
        self.drive_toggle.grid(row=2, column=0, columnspan=3, sticky="w", pady=(0, 8))
        for axis, (name, keys) in enumerate(DRIVE_AXIS_LABELS):
            ttk.Label(frame, text=name).grid(row=3 + axis, column=0, sticky="w")
            tk.Scale(frame, from_=-100, to=100, orient="horizontal", variable=self.axis_values[axis],
                     highlightthickness=0).grid(row=3 + axis, column=1, sticky="ew", padx=10)
            ttk.Label(frame, text=keys).grid(row=3 + axis, column=2, sticky="w")
        ttk.Button(frame, text="Center all axes", command=self.center_axes).grid(
            row=9, column=0, sticky="w", pady=8)
        ttk.Label(frame, text="Max motor power (%)").grid(row=10, column=0, sticky="w")
        tk.Scale(frame, from_=10, to=100, orient="horizontal", variable=self.drive_power, highlightthickness=0,
                 command=self.set_drive_power).grid(row=10, column=1, sticky="ew", padx=10)
        ttk.Label(frame, text="Key strength (% of axis)").grid(row=11, column=0, sticky="w")
        tk.Scale(frame, from_=10, to=100, orient="horizontal", variable=self.key_strength,
                 highlightthickness=0).grid(row=11, column=1, sticky="ew", padx=10)
        ttk.Label(frame, textvariable=self.drive_output, font=("TkDefaultFont", 13)).grid(
            row=12, column=0, columnspan=3, sticky="w", pady=(10, 0))
        ttk.Label(frame, text="Axes are body axes: surge + forward, sway + right, heave + down, "
                  "roll + right side down, pitch + nose up, yaw + nose right. Full scale on one axis "
                  "drives its busiest motor to the power limit. Combined demands shrink together, "
                  "keeping the direction. The vehicle floats, so holding depth needs some heave down.",
                  wraplength=820).grid(row=13, column=0, columnspan=3, sticky="w", pady=(8, 0))

    def toggle_drive(self):
        if not self.drive_enabled.get():
            self.stop()
            return
        if self.mixer is None or self.controller.fault is not None or self.closing:
            self.drive_enabled.set(False)
            return
        # Drive replaces automatic depth control; the next poll sends the mix.
        self.auto_enabled.set(False)
        self.root.focus_set()
        self.status.set("Six-axis drive on. Use the sliders or keys; Space stops.")

    def center_axes(self):
        for variable in self.axis_values:
            variable.set(0)

    def set_drive_power(self, value):
        if self.mixer is not None:
            self.mixer.set_power(int(float(value)))

    def clear_drive_keys(self):
        for job in self.release_jobs.values():
            self.root.after_cancel(job)
        self.release_jobs.clear()
        self.held_keys.clear()

    @staticmethod
    def _drive_key(event):
        if event.widget.winfo_class() in ("Entry", "TEntry", "Spinbox", "TSpinbox"):
            return None
        key = event.keysym if len(event.keysym) > 1 else event.keysym.lower()
        return key if key in DRIVE_KEYS or key == "space" else None

    def drive_key_down(self, event):
        if not self.drive_enabled.get():
            return
        key = self._drive_key(event)
        if key == "space":
            self.stop()
        elif key is not None:
            job = self.release_jobs.pop(key, None)
            if job is not None:
                self.root.after_cancel(job)
            self.held_keys.add(key)

    def drive_key_up(self, event):
        key = self._drive_key(event)
        if key in self.held_keys:
            # Key auto-repeat sends release and press pairs: wait before letting go.
            self.release_jobs[key] = self.root.after(
                80, lambda: (self.held_keys.discard(key), self.release_jobs.pop(key, None)))

    def drive_demand(self):
        demand = [variable.get() / 100.0 for variable in self.axis_values]
        for key in self.held_keys:
            axis, sign = DRIVE_KEYS[key]
            demand[axis] += sign * self.key_strength.get() / 100.0
        return [max(-1.0, min(1.0, value)) for value in demand]

    def update_drive(self):
        if self.mixer is None or not self.drive_enabled.get():
            return
        speeds = self.mixer.pi_speeds(self.drive_demand())
        self.drive_output.set("Motors 1-6: " + " ".join(f"{v:+d}%" for v in speeds))
        if (self.busy or self.closing or self.controller.fault is not None
                or getattr(self.controller, "recovering", False)):
            return
        if speeds != tuple(self.controller.speeds):
            for variable, value in zip(self.values, speeds):
                variable.set(value)
            self.send(speeds)

    def start_camera(self):
        if self.camera is not None and not self.closing:
            self.camera_seen = None
            self.camera.start()
            self.update_camera()

    def stop_camera(self):
        if self.camera is not None:
            self.camera.stop()
            self.update_camera()

    def update_camera(self):
        if self.camera is None:
            return
        import tkinter as tk

        self.camera.poll()
        running = self.camera.running
        stopping = self.camera.stopping_at is not None
        self.camera_start.configure(state="disabled" if running or self.closing else "normal")
        self.camera_stop.configure(state="normal" if running and not stopping and not self.closing else "disabled")
        text = self.camera.status
        latest = self.camera.latest
        if not running or stopping:
            self.camera_preview.configure(image="", text=text)
            self.camera_image = None
        elif latest is not None:
            received_at, message = latest
            age = time.monotonic() - received_at
            if age > 3:
                text = f"Camera feed stale ({age:.0f} s since last frame). {text}"
                self.camera_preview.configure(image="", text="Camera feed stale; waiting for frames...")
                self.camera_image = None
            elif received_at != self.camera_seen:
                try:
                    photo = tk.PhotoImage(master=self.root, data=message["image"], format="PPM")
                    self.camera_preview.configure(image=photo, text="")
                    self.camera_image = photo
                    self.camera_seen = received_at
                except (tk.TclError, KeyError) as error:
                    text = f"Camera preview error: {error}"
        self.camera_status.set(text)

    def copy_group(self):
        if self.auto_enabled.get() or self.drive_enabled.get() or self.busy or self.closing:
            return
        try:
            value = int(self.group_value.get())
            if not -100 <= value <= 100:
                raise ValueError
        except ValueError:
            self.status.set("Use an integer speed from -100 to 100.")
            return
        for variable in self.values:
            variable.set(value)
        self.status.set("Group speed copied. Click Apply to send it.")

    def apply(self):
        if (self.auto_enabled.get() or self.drive_enabled.get() or self.busy or self.closing
                or getattr(self.controller, "recovering", False) or self.controller.fault is not None):
            return
        try:
            values = tuple(int(variable.get()) for variable in self.values)
            if any(not -100 <= value <= 100 for value in values):
                raise ValueError
        except ValueError:
            self.status.set("Use integer speeds from -100 to 100 for all six motors.")
            return
        self.send(values)

    def toggle_auto(self):
        if (self.busy or self.closing or getattr(self.controller, "recovering", False)
                or self.controller.fault is not None):
            self.auto_enabled.set(getattr(self.controller, "depth_control", None) is not None)
            return
        if not self.auto_enabled.get():
            self.stop()
            return
        self.drive_enabled.set(False)
        self.center_axes()
        self.clear_drive_keys()
        try:
            settings = DepthControl(
                tuple(int(value.get()) for value in self.depth_speeds),
                min_distances_cm=tuple(float(value.get()) for value in self.depth_min_distances),
                max_distances_cm=tuple(float(value.get()) for value in self.depth_max_distances))
        except ValueError as error:
            self.auto_enabled.set(False)
            self.status.set(f"Automatic control: {error}")
            return
        for variable in self.values:
            variable.set(0)
        self.send((0,) * MOTOR_COUNT, depth_control=settings)

    def send(self, values, depth_control=None):
        self.busy = True
        self.set_controls(False)
        self.status.set("Stopping all motors..." if not any(values) else "Applying speeds...")

        def request():
            try:
                if depth_control is None:
                    self.controller.set_speeds(values)
                else:
                    self.controller.enable_depth_control(depth_control)
                self.results.put(None)
            except Exception as error:
                self.results.put(error)

        self.worker = threading.Thread(target=request, daemon=True)
        self.worker.start()

    def stop(self):
        self.auto_enabled.set(False)
        self.drive_enabled.set(False)
        self.center_axes()
        self.clear_drive_keys()
        self.drive_output.set("Motors 1-6: stopped")
        for variable in self.values:
            variable.set(0)
        self.group_value.set(0)
        if self.controller.fault is not None:
            self.status.set(f"Motor link failed; PWM stopped: {self.controller.fault}")
        elif self.busy:
            # No queued motion commands: stop is the next request after the
            # in-flight operation completes, including its reversal interval.
            self.stop_requested = True
            self.status.set("Stopping after the current request...")
        elif not self.closing:
            self.send((0,) * MOTOR_COUNT)

    def set_controls(self, enabled):
        for widget in self.controls:
            widget.configure(state="normal" if enabled and not self.auto_enabled.get()
                             and not self.drive_enabled.get() else "disabled")
        self.auto_toggle.configure(state="normal" if enabled else "disabled")

    def poll(self):
        if self.shutdown_requested.is_set() and not self.closing:
            self.close()
            if not self.busy:
                return
        try:
            result = self.results.get_nowait()
        except queue.Empty:
            pass
        else:
            self.busy = False
            self.worker.join()
            if result is not None:
                self.auto_enabled.set(False)
                self.drive_enabled.set(False)
                self.status.set(f"Command failed: {result}")
            else:
                self.status.set("All motors stopped." if not any(self.controller.speeds)
                                else "Six-axis drive on." if self.drive_enabled.get() else "Speeds applied.")
            if self.closing:
                self.root.destroy()
                return
            if self.stop_requested:
                self.stop_requested = False
                if self.controller.fault is None:
                    self.send((0,) * MOTOR_COUNT)
        for variable, speed in zip(self.applied, self.controller.speeds):
            variable.set(f"{speed:+d}%")
        if self.controller.fault is not None:
            self.auto_enabled.set(False)
            self.drive_enabled.set(False)
            self.status.set(f"Motor link failed; PWM stopped: {self.controller.fault}")
        elif not self.closing and getattr(self.controller, "link_notice", ""):
            self.status.set(self.controller.link_notice)
        elif self.auto_enabled.get() and not self.busy and not self.closing:
            self.status.set("Automatic control active: speed scales over each pair's distance limits; no good reading stops its pair.")
        self.update_drive()
        self.update_distance()
        self.update_imu()
        self.update_thermals()
        self.update_signals()
        self.update_camera()
        output_problem = self.update_outputs()
        if (output_problem and self.controller.fault is None and not self.busy
                and not self.closing and not getattr(self.controller, "recovering", False)):
            self.status.set(output_problem)
        self.set_controls(not self.busy and not self.closing and self.controller.fault is None
                          and not getattr(self.controller, "recovering", False))
        self.root.after(50, self.poll)

    def _build_signal_table(self, tk, ttk, parent, row):
        """Per motor: Pi DIR pin set and measured, ESP32 PWM pin and duty."""
        box = ttk.LabelFrame(parent, text="Motor signals (for wiring checks)", padding=8)
        box.grid(row=row, column=0, columnspan=4, sticky="ew", pady=(10, 0))
        headings = ("Motor", "Pi DIR pin", "DIR set", "DIR measured", "ESP32 PWM pin", "PWM duty")
        for column, text in enumerate(headings):
            ttk.Label(box, text=text, font=("TkDefaultFont", 10, "bold")).grid(
                row=0, column=column, sticky="w", padx=(0, 14))
        channel_map = getattr(getattr(self.controller, "pwm", None), "channel_map", DEFAULT_PWM_MAP)
        self.signal_labels = []
        for motor in range(MOTOR_COUNT):
            pwm_pin = PWM_GPIO_PINS[channel_map[motor]]
            texts = (f"Motor {motor + 1}",
                     f"GPIO{DIRECTION_PINS[motor]} (header pin {DIRECTION_HEADER_PINS[motor]})",
                     "-", "-", f"GPIO{pwm_pin}", "-")
            labels = []
            for column, text in enumerate(texts):
                label = tk.Label(box, text=text, anchor="w")
                label.grid(row=motor + 1, column=column, sticky="w", padx=(0, 14))
                labels.append(label)
            self.signal_labels.append(labels)
        self.signal_note = tk.StringVar(parent, value="")
        ttk.Label(box, textvariable=self.signal_note, wraplength=760).grid(
            row=MOTOR_COUNT + 1, column=0, columnspan=len(headings), sticky="w", pady=(6, 0))
        self.signal_default_fg = self.signal_labels[0][3].cget("fg")

    def update_signals(self):
        sample = getattr(self.controller, "output_sample", None)
        speeds = sample[0] if sample else tuple(self.controller.speeds)
        directions = sample[1] if sample else None
        levels, error = self.pin_levels.latest if (self.pin_levels and self.pin_levels.latest) else (None, "")
        mismatch = False
        for motor, labels in enumerate(self.signal_labels):
            speed = speeds[motor]
            if directions is None:
                labels[2].config(text="unknown")
            else:
                labels[2].config(text=("HIGH (forward)" if directions[motor] else "LOW (reverse)")
                                 + ("" if speed else ", stopped"))
            measured = levels.get(DIRECTION_PINS[motor]) if levels else None
            if measured is None:
                labels[3].config(text="unavailable", fg=self.signal_default_fg)
            else:
                function, level = measured
                wrong = directions is not None and (level == "hi") != bool(directions[motor])
                not_output = function != "op"
                mismatch |= wrong or not_output
                labels[3].config(text=level.upper() + ("" if function == "op" else f" (pin is {function}, not output)"),
                                 fg="#b42318" if wrong or not_output else self.signal_default_fg)
            labels[5].config(text=f"{abs(speed)}%")
        if levels is None:
            self.signal_note.set(f"Measured levels unavailable: {error}" if error else "Reading pins...")
        elif mismatch:
            self.signal_note.set("Red: the pin does not match what the program set. Something else is driving "
                                 "or shorting that pin.")
        else:
            self.signal_note.set("Measured levels match. If a motor still turns one way only, the DIR wire or "
                                 "its ground is not reaching the driver: measure DIR to GND at the driver.")

    def update_outputs(self):
        sample = getattr(self.controller, "output_sample", None)
        if sample is None:
            return None
        speeds, directions, error = sample
        ack_at = getattr(self.controller, "last_pwm_ack_at", None)
        age = time.monotonic() - ack_at if ack_at is not None else None
        ack_text = f"{age:.1f} s ago" if age is not None else "unavailable"
        pins = (" ".join(f"M{motor + 1}={direction}"
                         for motor, direction in enumerate(directions))
                if directions is not None else f"read error: {error}")
        self.output_status.set(f"PWM acknowledged: {ack_text}. Pi direction GPIO: {pins}\n"
                               "DIR 1 = forward; DIR 0 = reverse; zero PWM = stopped. Feedback does not measure rotation.")
        if age is None or age > 1.0:
            return "Motor updates stale; the ESP32 watchdog may have stopped PWM. Check terminal output."
        expected = tuple(int(speed > 0) for speed in speeds)
        if directions is None or directions != expected:
            return "Motor direction GPIO feedback disagrees with applied speeds. Check terminal output."
        return None

    def update_distance(self):
        samples = getattr(self.controller, "ultrasonic_samples",
                          (getattr(self.controller, "ultrasonic_sample", None), None))
        for sensor in range(len(self.distances)):
            sample = samples[sensor] if sensor < len(samples) else None
            text = self.distance_text(sample)
            self.distances[sensor].set(f"Ultrasonic {sensor + 1}: {text}")

    def distance_text(self, sample):
        if self.controller.fault is not None:
            text = "unavailable (motor link failed)"
        elif getattr(self.controller, "recovering", False):
            text = "unavailable (I2C reconnecting)"
        elif sample is None:
            text = "unavailable (waiting for sensor firmware)"
        else:
            received_at, state, mm = sample
            if time.monotonic() - received_at > ULTRASONIC_STALE_SECONDS:
                text = "stale (no recent readings)"
            elif state == 1:
                text = f"{mm / 10:.1f} cm"
            elif state == 2:
                text = "no underwater echo / outside 2-300 cm range"
            elif state == 3:
                text = "no valid UART response (check RX/TX, power and baud rate)"
            else:
                text = "waiting for first measurement..."
        return text

    def update_imu(self):
        imu = getattr(self.controller, "imu", None)
        labels = {"accel": "Acceleration", "gyro": "Rotation rate",
                  "mag": "Magnetic field", "barometer": "Temperature / pressure"}
        acceleration = None
        for group, variable in self.imu_values.items():
            reading = imu.readings[group] if imu is not None else None
            if self.controller.fault is not None:
                text = "unavailable (motor link failed; polling stopped)"
            elif imu is None:
                text = "disabled"
            elif reading is None:
                text = "waiting for sensor detection..."
            elif reading.error:
                text = f"unavailable ({reading.error})"
            elif time.monotonic() - reading.at > imu.STALE_SECONDS:
                text = "stale (no recent reading)"
            elif group == "barometer":
                temperature, pressure = reading.values
                text = f"{temperature:.2f} C / {pressure:.2f} hPa"
            else:
                x, y, z = reading.values
                if group == "mag":
                    text = f"X {x:d}  Y {y:d}  Z {z:d} raw counts"
                else:
                    unit = "g" if group == "accel" else "deg/s"
                    text = f"X {x:+.3f}  Y {y:+.3f}  Z {z:+.3f} {unit}"
                if group == "accel":
                    acceleration = reading.values
            variable.set(f"{labels[group]}: {text}")
        tilt = imu.tilt(acceleration) if acceleration is not None else None
        if tilt is None:
            self.imu_tilt.set("Tilt: unavailable (requires fresh acceleration)")
        else:
            roll, pitch = tilt
            self.imu_tilt.set(f"Tilt from acceleration: roll {roll:+.1f} deg, "
                              f"pitch {pitch:+.1f} deg (valid when nearly stationary)")

    def update_thermals(self):
        if self.thermals is None:
            self.pi_temperature.set("CPU temperature: disabled")
            self.pi_throttle.set("Throttling: disabled")
            return
        temperature, throttle, severity = pi_thermal_text(self.thermals.latest, time.monotonic())
        self.pi_temperature.set(temperature)
        self.pi_throttle.set(throttle)
        color = {"critical": "#b42318", "warning": "#b54708"}.get(severity, self.pi_temperature_fg)
        self.pi_temperature_label.configure(fg=color)

    def close(self):
        self.closing = True
        if self.camera is not None:
            self.camera.stop()
        self.set_controls(False)
        self.status.set("Stopping and closing...")
        if not self.busy:
            self.root.destroy()  # main's finally stops motors before closing I2C.

def load_drive_mixer(path):
    """(ManualMixer or None, notice for the drive tab)."""
    if path is None:
        return None, None
    try:
        if __package__:
            from .stabilization import params as vehicle_params
            from .stabilization.manual import ManualMixer
        else:
            from stabilization import params as vehicle_params
            from stabilization.manual import ManualMixer
        params = vehicle_params.load(path)
        if not params["motor"].get("map_verified"):
            return None, f"{path}: motor map not verified. Run identify_motors.py first; six-axis drive is off."
        return ManualMixer(params), None
    except Exception as error:
        return None, f"Six-axis drive is off: {error}"


def run_gui(controller, camera=None, mixer=None, drive_notice=None):
    try:
        import tkinter as tk
    except ImportError as error:
        raise RuntimeError("Install GUI support: sudo apt install python3-tk") from error
    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise RuntimeError("GUI needs a desktop display; run on the Pi desktop or use SSH X forwarding") from error
    app = None
    previous_handlers = {}
    thermals = PiThermalMonitor()
    pin_levels = PinLevelMonitor()
    try:
        app = MotorGui(root, controller, camera=camera, thermals=thermals, mixer=mixer, drive_notice=drive_notice,
                       pin_levels=pin_levels)
        # Tk callbacks can swallow KeyboardInterrupt; request a normal GUI
        # shutdown from the next poll instead, without touching Tk in a handler.
        for name in ("SIGINT", "SIGTERM", "SIGHUP"):
            signum = getattr(signal, name, None)
            if signum is not None:
                previous_handlers[signum] = signal.signal(
                    signum, lambda signum, frame: app.shutdown_requested.set())
        root.mainloop()
    finally:
        thermals.close()
        pin_levels.close()
        if camera is not None:
            camera.stop()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        # Also cover Ctrl+C/SIGTERM while a hardware request is in flight.
        if app is not None and app.worker is not None:
            app.worker.join()
        try:
            root.destroy()
        except tk.TclError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bus", type=int, default=1, help="I2C bus number (default: 1)")
    parser.add_argument("--address", type=lambda value: int(value, 0), default=I2C_ADDRESS,
                        help="ESP32 7-bit I2C address (default: 0x32)")
    parser.add_argument("--gui", action="store_true", help="open the optional six-motor desktop GUI")
    parser.add_argument("--no-imu", action="store_true", help="disable SEN0140 polling in the GUI")
    parser.add_argument("--no-camera", action="store_true", help="disable automatic camera startup in the GUI")
    parser.add_argument("--camera-backend", choices=("auto", "imx500", "ncnn", "pytorch"), default="auto",
                        help="auto selects IMX500 when its export exists, otherwise trained best.pt on the Pi CPU")
    parser.add_argument("--camera-model", type=Path, help="trained .pt file or camera model export directory")
    parser.add_argument("--camera-python", help="camera worker Python (default: matching repo vision environment)")
    parser.add_argument("--camera-conf", type=float, default=0.5, help="camera detection confidence threshold")
    parser.add_argument("--camera-fps", type=int, default=16, help="requested camera FPS")
    parser.add_argument("--trace-motors", action="store_true",
                        help="log applied PWM, direction GPIO readback and acknowledgement age")
    parser.add_argument("--pwm-map", type=parse_pwm_map, default=DEFAULT_PWM_MAP,
                        metavar="C1,C2,C3,C4,C5,C6",
                        help="ESP32 PWM channels for Pi motors 1-6 (default: 4,5,6,1,2,3)")
    parser.add_argument("--gpiochip", type=int, help="header GPIO chip index (default: detect by label)")
    parser.add_argument("--params", type=Path,
                        help="vehicle parameters with a verified motor map (motors.json): enables six-axis drive")
    parser.add_argument("--diagnose", action="store_true", help="inspect GPIO chips/pin owners without changing pins")
    args = parser.parse_args()
    if args.bus < 0 or not 0x08 <= args.address <= 0x77:
        parser.error("Use a nonnegative bus and a 7-bit address from 0x08 to 0x77")
    if args.gpiochip is not None and args.gpiochip < 0:
        parser.error("--gpiochip must be nonnegative")
    if not math.isfinite(args.camera_conf) or not 0 <= args.camera_conf <= 1 or args.camera_fps <= 0:
        parser.error("--camera-conf must be 0-1 and --camera-fps must be positive")
    if args.diagnose:
        try:
            return diagnose_gpio(args.gpiochip)
        except Exception as error:
            print(f"GPIO diagnostic error: {error}", file=sys.stderr)
            return 1
    try:
        from gpiozero import DigitalOutputDevice
        from smbus2 import SMBus, i2c_msg
    except ImportError:
        print("Install dependencies: sudo apt install python3-gpiozero python3-smbus2", file=sys.stderr)
        return 1
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    pin_factory = None
    camera = None
    try:
        pin_factory = make_gpio_factory(args.gpiochip)
        with SMBus(args.bus) as bus:
            imu = None
            if args.gui and not args.no_imu:
                if __package__:
                    from .sen0140 import Sen0140
                else:
                    from sen0140 import Sen0140
                imu = Sen0140(bus)
            if args.trace_motors or args.pwm_map != DEFAULT_PWM_MAP:
                print("Motor PWM mapping: " + ", ".join(
                    f"M{motor + 1}=ESP32 GPIO{PWM_GPIO_PINS[channel]} (channel {channel + 1})"
                    for motor, channel in enumerate(args.pwm_map)))
            controller = MotorController(I2CPwm(bus, i2c_msg, args.address, args.pwm_map),
                                         make_output_factory(pin_factory, DigitalOutputDevice),
                                         imu=imu, trace=args.trace_motors)
            try:
                if args.gui:
                    if not args.no_camera:
                        if __package__:
                            from .camera_control import CameraConfig, CameraSession
                        else:
                            from camera_control import CameraConfig, CameraSession
                        camera = CameraSession(CameraConfig(args.camera_backend, args.camera_model,
                                                            args.camera_python, args.camera_conf, args.camera_fps))
                    mixer, drive_notice = load_drive_mixer(args.params)
                    run_gui(controller, camera=camera, mixer=mixer, drive_notice=drive_notice)
                    return 1 if controller.fault is not None else 0
                print(f"Six motors ready; I2C /dev/i2c-{args.bus}, address 0x{args.address:02x}.")
                print(HELP)
                while controller.fault is None:
                    command = parse_command(input("motors> "))
                    if command is None:
                        print("Invalid command.\n" + HELP)
                        continue
                    action, values = command
                    if action in ("q", "quit", "exit"):
                        break
                    if action == "help":
                        print(HELP)
                        continue
                    if action == "motor":
                        controller.set_motor(*values)
                    else:
                        controller.set_speeds((0,) * MOTOR_COUNT if action == "s" else values)
                    print("Motors 1-6:", " ".join(f"{v:+d}%" for v in controller.speeds))
                if controller.fault is not None:
                    raise OSError(str(controller.fault))
            finally:
                try:
                    controller.close()
                finally:
                    if camera is not None:
                        camera.close()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped and exited.")
    except Exception as error:
        print(f"Motor controller error: {error}", file=sys.stderr)
        return 1
    finally:
        if pin_factory is not None:
            try:
                pin_factory.close()
            except Exception as error:
                print(f"GPIO cleanup error: {error}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
