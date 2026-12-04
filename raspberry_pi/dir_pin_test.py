"""Hold the motor direction pins HIGH or LOW, and spin all six motors at 10%, for wiring checks.

    python3 -m raspberry_pi.dir_pin_test

Commands:
  h    all direction pins HIGH (forward)
  l    all direction pins LOW (reverse)
  1-6  toggle one motor's direction pin
  s    spin all six motors at 10% in the directions set
  o3   spin only motor 3 (any of 1-6) at 10%, the others stopped
  x    stop all motors (PWM 0)
  q    stop and quit

After each command it prints the level set and the level measured on each pin.
While stopped, the pins hold what h, l and 1-6 set, for measuring with a meter.
While spinning, changing a direction stops that motor for 0.5 s first, then
reverses it. On an MDD10A, measure each DIR input against the GND pin on the
same control header: about 3.3 V when HIGH, 0 V when LOW. Close the motor GUI
first: only one program can own the pins and the ESP32 link.
"""

import sys

from . import motor_control as mc

SPIN_PERCENT = 10


def show(controller, read_levels):
    try:
        levels, error = read_levels(), ""
    except Exception as read_error:
        levels, error = {}, str(read_error)
    print(f"{'Motor':<7}{'Pi GPIO':<9}{'Header pin':<12}{'Set':<6}{'Measured':<10}PWM")
    for motor, (output, pin) in enumerate(zip(controller.outputs, mc.DIRECTION_PINS)):
        measured = levels.get(pin)
        text = "?" if measured is None else measured[1].upper()
        note = ""
        if measured is not None and (measured[1] == "hi") != bool(output.value):
            note = "  <- differs from set: something drives or shorts this pin"
        print(f"{motor + 1:<7}{pin:<9}{mc.DIRECTION_HEADER_PINS[motor]:<12}"
              f"{'HIGH' if output.value else 'LOW':<6}{text:<10}{controller.speeds[motor]:+d}%{note}")
    if error:
        print(f"Measured levels unavailable: {error}")


def apply(controller, forward, spinning):
    """Send the directions in `forward`. spinning: False, True for all six, or one motor number."""
    if spinning:
        controller.set_speeds(tuple((SPIN_PERCENT if f else -SPIN_PERCENT)
                                    if spinning is True or spinning == motor + 1 else 0
                                    for motor, f in enumerate(forward)))
        if spinning is not True:
            # Hold the stopped motors' pins too, so only the spinning one differs.
            for motor, (output, f) in enumerate(zip(controller.outputs, forward)):
                if motor + 1 != spinning:
                    output.on() if f else output.off()
        return
    controller.set_speeds((0,) * mc.MOTOR_COUNT)
    # PWM is confirmed zero, so setting DIR cannot move a motor.
    for output, f in zip(controller.outputs, forward):
        output.on() if f else output.off()


def main(argv=None):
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
                print("Motors stopped, all direction pins LOW. Keep hands clear of the propellers before s.")
                show(controller, mc.read_pin_levels)
                while True:
                    command = input(f"\nh/l = all HIGH/LOW, 1-6 = toggle one, s = spin all at {SPIN_PERCENT}%, "
                                    "o1-o6 = spin only that motor, x = stop, q = quit: ").strip().lower()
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
                    else:
                        print("Answer h, l, 1-6, s, o1-o6, x or q.")
                        continue
                    apply(controller, forward, spinning)
                    if controller.fault is not None:
                        raise OSError(str(controller.fault))
                    show(controller, mc.read_pin_levels)
            finally:
                controller.close()
    except (KeyboardInterrupt, EOFError):
        print()
    except Exception as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    finally:
        pin_factory.close()
        print("Motors stopped, direction pins LOW and released.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
