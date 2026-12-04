"""Hold the thruster direction pins HIGH or LOW, and spin thrusters at 10%, for wiring checks.

    python3 -m raspberry_pi.dir_pin_test [--params motors.json]

Everything is labelled by thruster, T1-T6. The motor map in --params
(motor.pi_motor) says which Pi motor, and so which DIR pin and PWM channel,
drives each thruster.

Commands:
  h    all direction pins HIGH (forward)
  l    all direction pins LOW (reverse)
  1-6  toggle the direction pin of thruster T1-T6
  s    spin all six thrusters at 10% in the directions set
  o3   spin only thruster T3 (any of 1-6) at 10%, the others stopped
  x    stop all thrusters (PWM 0)
  f    find which DIR pin reverses each thruster (guided, prints the pin map)
  q    stop and quit

After each command it prints the level set and the level measured on each pin.
While stopped, the pins hold what h, l and 1-6 set, for measuring with a meter.
While spinning, changing a direction stops that thruster for 0.5 s first, then
reverses it. On an MDD10A, measure each DIR input against the GND pin on the
same control header: about 3.3 V when HIGH, 0 V when LOW. Close the motor GUI
first: only one program can own the pins and the ESP32 link.
"""

import argparse
import sys
import time

from . import motor_control as mc

SPIN_PERCENT = 10
DEFAULT_PARAMS = "motors.json"


def load_map(path):
    """pi_motor[t] is the Pi motor (1-6) that drives thruster T(t+1)."""
    from .stabilization import params as P

    try:
        return list(P.load(path)["motor"]["pi_motor"])
    except Exception as error:
        print(f"Motor map not loaded from {path}: {error}\n"
              "Using Pi motor N for thruster TN. Pass --params with the vehicle map.")
        return list(range(1, mc.MOTOR_COUNT + 1))


def show(controller, read_levels, pi_motor):
    try:
        levels, error = read_levels(), ""
    except Exception as read_error:
        levels, error = {}, str(read_error)
    print(f"{'Thruster':<10}{'Pi motor':<10}{'DIR GPIO':<10}{'Header pin':<12}{'Set':<6}{'Measured':<10}PWM")
    for thruster, motor in enumerate(pi_motor):
        index = motor - 1
        output, pin = controller.outputs[index], mc.DIRECTION_PINS[index]
        measured = levels.get(pin)
        text = "?" if measured is None else measured[1].upper()
        note = ""
        if measured is not None and (measured[1] == "hi") != bool(output.value):
            note = "  <- differs from set: something drives or shorts this pin"
        print(f"{'T' + str(thruster + 1):<10}{motor:<10}{pin:<10}{mc.DIRECTION_HEADER_PINS[index]:<12}"
              f"{'HIGH' if output.value else 'LOW':<6}{text:<10}{controller.speeds[index]:+d}%{note}")
    if error:
        print(f"Measured levels unavailable: {error}")


def apply(controller, forward, spinning, pi_motor):
    """Send the directions in `forward` (indexed by thruster).

    spinning: False, True for all six, or one thruster number 1-6.
    """
    by_motor = [False] * mc.MOTOR_COUNT
    for thruster, motor in enumerate(pi_motor):
        by_motor[motor - 1] = forward[thruster]
    spin_motor = pi_motor[spinning - 1] if spinning is not True and spinning else None
    if spinning:
        controller.set_speeds(tuple((SPIN_PERCENT if f else -SPIN_PERCENT)
                                    if spinning is True or spin_motor == index + 1 else 0
                                    for index, f in enumerate(by_motor)))
        if spinning is not True:
            # Hold the stopped thrusters' pins too, so only the spinning one differs.
            for index, (output, f) in enumerate(zip(controller.outputs, by_motor)):
                if index + 1 != spin_motor:
                    output.on() if f else output.off()
        return
    controller.set_speeds((0,) * mc.MOTOR_COUNT)
    # PWM is confirmed zero, so setting DIR cannot move a thruster.
    for output, f in zip(controller.outputs, by_motor):
        output.on() if f else output.off()


SPIN_SECONDS = 2.0


def set_pins(controller, high_index=None):
    """All DIR pins LOW, except the one at `high_index` (0-5), with PWM at zero."""
    controller.set_speeds((0,) * mc.MOTOR_COUNT)
    for index, output in enumerate(controller.outputs):
        output.on() if index == high_index else output.off()


def spin_once(controller, motor, high_index, read):
    """Spin Pi motor `motor` at 10% for SPIN_SECONDS with only `high_index` HIGH.

    Only changed motors' pins move in set_speeds, so the other pins keep what
    set_pins put on them. The spinning motor's own pin follows the speed sign.
    """
    while True:
        set_pins(controller, high_index)
        own_high = high_index == motor - 1
        speeds = [0] * mc.MOTOR_COUNT
        speeds[motor - 1] = SPIN_PERCENT if own_high else -SPIN_PERCENT
        controller.set_speeds(tuple(speeds))
        time.sleep(SPIN_SECONDS)
        set_pins(controller, high_index)
        if read("  r = spin it again, Enter = continue: ").strip().lower() != "r":
            return


def find_pins(controller, pi_motor, read=input):
    """For each thruster, find the DIR pin that reverses it.

    Returns found: found[t] is the index (0-5) into DIRECTION_PINS of the pin
    that reverses thruster T(t+1), or None.
    """
    found = [None] * mc.MOTOR_COUNT
    for thruster, motor in enumerate(pi_motor):
        label = f"T{thruster + 1}"
        print(f"\n{label} (Pi motor {motor}). Reference spin: every DIR pin LOW. Watch its airflow.")
        if read("  Enter = spin, s = skip this thruster: ").strip().lower() == "s":
            continue
        spin_once(controller, motor, None, read)
        own = motor - 1
        taken = {i for i in found if i is not None}
        candidates = [own] + [i for i in range(mc.MOTOR_COUNT) if i != own]
        for index in [i for i in candidates if i not in taken]:
            pin = mc.DIRECTION_PINS[index]
            print(f"  {label} with only GPIO{pin} (header pin {mc.DIRECTION_HEADER_PINS[index]}) HIGH.")
            read("  Enter = spin: ")
            spin_once(controller, motor, index, read)
            answer = ""
            while answer not in ("y", "n"):
                answer = read(f"  Did {label} blow the opposite way to the reference? y/n: ").strip().lower()
            if answer == "y":
                found[thruster] = index
                print(f"  {label}: GPIO{pin} reverses it.")
                break
        else:
            print(f"  {label}: no pin reversed it. Check its DIR wire and driver.")
    set_pins(controller)
    print("\nResult:")
    for thruster, (motor, index) in enumerate(zip(pi_motor, found)):
        pin = "not found" if index is None else f"GPIO{mc.DIRECTION_PINS[index]} (header pin {mc.DIRECTION_HEADER_PINS[index]})"
        print(f"  T{thruster + 1} (Pi motor {motor}): {pin}")
    pins = list(mc.DIRECTION_PINS)
    for motor, index in zip(pi_motor, found):
        if index is not None:
            pins[motor - 1] = mc.DIRECTION_PINS[index]
    if None in found or len(set(pins)) != mc.MOTOR_COUNT:
        print("Incomplete: DIRECTION_PINS cannot be set from this run.")
    else:
        print(f"DIRECTION_PINS = {tuple(pins)}  (motor_control.py, indexed by Pi motor)")
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", default=DEFAULT_PARAMS,
                        help=f"vehicle parameters with the motor map (default {DEFAULT_PARAMS})")
    args = parser.parse_args(argv)
    pi_motor = load_map(args.params)
    print("Motor map: " + ", ".join(f"T{t + 1} = Pi motor {m}" for t, m in enumerate(pi_motor)))

    from gpiozero import DigitalOutputDevice
    from smbus2 import SMBus, i2c_msg

    pin_factory = mc.make_gpio_factory(None)
    forward = [False] * mc.MOTOR_COUNT
    spinning = False
    try:
        with SMBus(1) as bus:
            controller = mc.MotorController(mc.I2CPwm(bus, i2c_msg, mc.I2C_ADDRESS, mc.DEFAULT_PWM_MAP),
                                            mc.make_output_factory(pin_factory, DigitalOutputDevice))
            try:
                print("Thrusters stopped, all direction pins LOW. Keep hands clear of the propellers before s.")
                show(controller, mc.read_pin_levels, pi_motor)
                while True:
                    command = input(f"\nh/l = all HIGH/LOW, 1-6 = toggle T1-T6, s = spin all at {SPIN_PERCENT}%, "
                                    "o1-o6 = spin only T1-T6, x = stop, f = find DIR pins, q = quit: ").strip().lower()
                    if command == "q":
                        break
                    if command == "h":
                        forward = [True] * mc.MOTOR_COUNT
                    elif command == "l":
                        forward = [False] * mc.MOTOR_COUNT
                    elif command in ("1", "2", "3", "4", "5", "6"):
                        forward[int(command) - 1] = not forward[int(command) - 1]
                    elif command == "s":
                        spinning = True
                    elif command in ("o1", "o2", "o3", "o4", "o5", "o6"):
                        spinning = int(command[1])
                    elif command == "x":
                        spinning = False
                    elif command == "f":
                        spinning = False
                        forward = [False] * mc.MOTOR_COUNT
                        find_pins(controller, pi_motor)
                    else:
                        print("Answer h, l, 1-6, s, o1-o6, x, f or q.")
                        continue
                    apply(controller, forward, spinning, pi_motor)
                    if controller.fault is not None:
                        raise OSError(str(controller.fault))
                    show(controller, mc.read_pin_levels, pi_motor)
            finally:
                controller.close()
    except (KeyboardInterrupt, EOFError):
        print()
    except Exception as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    finally:
        pin_factory.close()
        print("Thrusters stopped, direction pins LOW and released.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
