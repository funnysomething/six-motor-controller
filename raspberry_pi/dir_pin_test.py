"""Hold all six motor direction pins HIGH or LOW, for checking DIR wiring with a meter.

    python3 -m raspberry_pi.dir_pin_test

Commands: h = all HIGH, l = all LOW, 1-6 = toggle one motor's pin, q = quit.
After each change it prints the level set and the level measured on each pin.

It never talks to the ESP32, so PWM stays at zero and no motor runs: close the
motor GUI first, and the ESP32 watchdog stops PWM within 1 s of the GUI
closing. On an MDD10A, measure each DIR input against the GND pin on the same
control header: about 3.3 V when HIGH, 0 V when LOW.
"""

import sys

from . import motor_control as mc


def show(outputs, read_levels):
    try:
        levels, error = read_levels(), ""
    except Exception as read_error:
        levels, error = {}, str(read_error)
    print(f"{'Motor':<7}{'Pi GPIO':<9}{'Header pin':<12}{'Set':<6}Measured")
    for motor, (output, pin) in enumerate(zip(outputs, mc.DIRECTION_PINS)):
        measured = levels.get(pin)
        text = "?" if measured is None else measured[1].upper()
        if measured is not None and (measured[1] == "hi") != bool(output.value):
            text += "  <- differs from set: something drives or shorts this pin"
        print(f"{motor + 1:<7}{pin:<9}{mc.DIRECTION_HEADER_PINS[motor]:<12}"
              f"{'HIGH' if output.value else 'LOW':<6}{text}")
    if error:
        print(f"Measured levels unavailable: {error}")


def main(argv=None):
    from gpiozero import DigitalOutputDevice

    pin_factory = mc.make_gpio_factory(None)
    outputs = []
    try:
        for pin in mc.DIRECTION_PINS:
            outputs.append(DigitalOutputDevice(pin, initial_value=False, pin_factory=pin_factory))
        print("All direction pins LOW. PWM is untouched, so no motor runs.")
        show(outputs, mc.read_pin_levels)
        while True:
            command = input("\nh = all HIGH, l = all LOW, 1-6 = toggle one, q = quit: ").strip().lower()
            if command == "q":
                break
            if command == "h":
                for output in outputs:
                    output.on()
            elif command == "l":
                for output in outputs:
                    output.off()
            elif command in ("1", "2", "3", "4", "5", "6"):
                outputs[int(command) - 1].toggle()
            else:
                print("Answer h, l, 1-6 or q.")
                continue
            show(outputs, mc.read_pin_levels)
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        for output in outputs:
            output.off()
            output.close()
        pin_factory.close()
        print("Direction pins LOW and released.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
