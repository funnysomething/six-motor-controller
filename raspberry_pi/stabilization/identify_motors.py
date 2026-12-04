"""Find which Pi motor drives which thruster, and which way it pushes.

Run with the vehicle secured in water, or held with every propeller clear of
hands and cables. Each Pi motor spins forward, then reverse, at a low speed for
a few seconds. For each spin, answer which thruster on the diagram ran and which
way its water jet went. The vehicle is pushed the opposite way to the jet.
Any question after a spin takes r to spin it again. After each motor you can
redo it, and at the end any motor can be redone before the map is saved. The
output file is replaced only when all six motors are identified without problems.

    python3 -m raspberry_pi.stabilization.identify_motors --params vehicle.json --output vehicle.json
    python3 -m raspberry_pi.stabilization.identify_motors --verify vehicle.json

Thruster labels follow the thruster diagram: T1 starboard and T2 port push
forward and back, T3 front starboard, T4 front port and T5 aft push up and
down, T6 in the middle pushes sideways.
"""

import argparse
from dataclasses import dataclass, field
import sys
import time

import numpy as np

from . import params as P

# Jet direction answers, as body-axis unit vectors (X forward, Y starboard, Z down).
JET = {"f": (1, 0, 0), "b": (-1, 0, 0), "s": (0, 1, 0), "p": (0, -1, 0), "d": (0, 0, 1), "u": (0, 0, -1)}
JET_NAMES = {"f": "forward", "b": "back", "s": "starboard", "p": "port", "d": "down", "u": "up"}


@dataclass
class Observation:
    pi_motor: int
    thruster: int  # 1-6, 0 for none, -1 for more than one
    jet_positive: str = None  # jet direction for a positive command, or "?"
    jet_negative: str = None


@dataclass
class Result:
    pi_motor: list = field(default_factory=lambda: [None] * 6)  # per thruster T1..T6
    polarity: list = field(default_factory=lambda: [None] * 6)
    problems: list = field(default_factory=list)

    @property
    def complete(self):
        return not self.problems and None not in self.pi_motor and None not in self.polarity


def analyse(observations, thrusters):
    """Turn answers into a thruster-to-motor map and polarity, or list the problems."""
    result = Result()
    seen = {}
    for obs in observations:
        m = obs.pi_motor
        if obs.thruster == 0:
            result.problems.append(
                f"Pi motor {m}: no thruster ran. Raise --percent past the starting duty, "
                "or check its driver power and PWM wire.")
            continue
        if obs.thruster < 0:
            result.problems.append(
                f"Pi motor {m}: more than one thruster ran. Enable lines may be shared; "
                "see 'All six motors work together, but subsets do not' in raspberry_pi/README.md.")
            continue
        if obs.thruster in seen:
            result.problems.append(f"T{obs.thruster} ran for Pi motors {seen[obs.thruster]} and {m}.")
            continue
        seen[obs.thruster] = m
        index = obs.thruster - 1
        result.pi_motor[index] = m
        if "?" in (obs.jet_positive, obs.jet_negative):
            result.problems.append(f"T{obs.thruster} (Pi motor {m}): jet direction not seen; repeat in water.")
            continue
        if obs.jet_positive == obs.jet_negative:
            result.problems.append(
                f"T{obs.thruster} (Pi motor {m}): the jet went {JET_NAMES[obs.jet_positive]} both ways, so "
                f"Pi DIR pin {m} does not reach this driver. Its PWM and DIR come from different "
                "drivers: fix --pwm-map or the wiring.")
            continue
        if obs.jet_negative != {"f": "b", "b": "f", "s": "p", "p": "s", "u": "d", "d": "u"}[obs.jet_positive]:
            result.problems.append(f"T{obs.thruster} (Pi motor {m}): the jet did not reverse along one axis; repeat.")
            continue
        force = -np.array(JET[obs.jet_positive], dtype=float)
        axis = np.asarray(thrusters[index]["axis"], dtype=float)
        along = float(force @ axis)
        if abs(along) < 0.5:
            expected = " or ".join(JET_NAMES[k] for k, v in JET.items() if abs(np.dot(v, axis)) > 0.5)
            result.problems.append(
                f"T{obs.thruster} (Pi motor {m}): its jet went {JET_NAMES[obs.jet_positive]}, but T{obs.thruster} "
                f"should blow {expected}. Check the label you gave, or the thruster's mounting.")
            continue
        # Positive Pi command pushes along +axis -> the map's forward spin gives forward_sign.
        result.polarity[index] = int(np.sign(along) * thrusters[index]["forward_sign"])
    for t in range(1, 7):
        if t not in seen:
            result.problems.append(f"T{t} never ran.")
    return result


def apply_to_params(params, result):
    if not result.complete:
        raise ValueError("Motor map incomplete:\n  " + "\n  ".join(result.problems))
    params["motor"]["pi_motor"] = list(result.pi_motor)
    params["motor"]["polarity"] = list(result.polarity)
    params["motor"]["map_verified"] = True
    return params


# Interactive parts -------------------------------------------------------------

def ask(prompt, choices, read=input):
    while True:
        answer = read(prompt).strip().lower()
        if answer in choices:
            return answer
        print("  Answer one of: " + ", ".join(choices))


def ask_again(prompt, choices, again, read=input):
    """ask(), where r runs again() and asks once more: for a spin the operator missed."""
    while True:
        answer = ask(prompt + "(r = spin it again) ", list(choices) + ["r"], read)
        if answer != "r":
            return answer
        again()


def ask_thruster(read=input, again=lambda: None):
    answer = ask_again("  Which thruster ran? 1-6 from the diagram, 0 = none, x = more than one ",
                       [str(i) for i in range(7)] + ["x"], again, read)
    return -1 if answer == "x" else int(answer)


def ask_jet(read=input, again=lambda: None):
    return ask_again("  Which way did the water jet go? f/b forward/back, p/s port/starboard, u/d up/down, "
                     "? = could not tell ", list(JET) + ["?"], again, read)


def observe(spin, m, read=input, percent=30):
    """One Pi motor: which thruster ran, and its jet each way."""
    print(f"\nPi motor {m}: forward {percent}%")
    forward = lambda: spin(m, percent)  # noqa: E731
    reverse = lambda: spin(m, -percent)  # noqa: E731
    forward()
    thruster = ask_thruster(read, forward)
    if thruster <= 0:
        return Observation(m, thruster)
    jet_positive = ask_jet(read, forward)
    print(f"Pi motor {m}: reverse {percent}%")
    reverse()
    jet_negative = ask_jet(read, reverse)
    return Observation(m, thruster, jet_positive, jet_negative)


def describe(obs):
    if obs.thruster == 0:
        return f"Pi motor {obs.pi_motor}: no thruster ran"
    if obs.thruster < 0:
        return f"Pi motor {obs.pi_motor}: more than one thruster ran"
    return (f"Pi motor {obs.pi_motor}: T{obs.thruster}, jet {JET_NAMES.get(obs.jet_positive, '?')} on +, "
            f"{JET_NAMES.get(obs.jet_negative, '?')} on -")


def identify(spin, read=input, motors=range(1, 7), percent=30, review=False, thrusters=None):
    """spin(pi_motor, signed_percent) runs one motor briefly, then stops it.

    With review, each motor's answers can be redone right away, and at the
    end any motor can be redone before the map is worked out.
    """
    observations = {}
    for m in motors:
        while True:
            observations[m] = observe(spin, m, read, percent)
            if not review:
                break
            print("  " + describe(observations[m]))
            if ask(f"  Enter = next motor, r = redo Pi motor {m}: ", ["", "r"], read) == "":
                break
    while review:
        print("\nAnswers so far:")
        for m in motors:
            print("  " + describe(observations[m]))
        if thrusters is not None:
            problems = analyse([observations[m] for m in motors], thrusters).problems
            print("Problems:\n  " + "\n  ".join(problems) if problems else "No problems found.")
        answer = ask("Enter = use these, or a Pi motor number to redo it: ",
                     [""] + [str(m) for m in motors], read)
        if answer == "":
            break
        observations[int(answer)] = observe(spin, int(answer), read, percent)
    return [observations[m] for m in motors]


def verify(spin, params, read=input, percent=30):
    """Spin each thruster, by its diagram label, so it pushes along +axis."""
    motor = params["motor"]
    failures = []
    for i, thruster in enumerate(params["thrusters"]):
        axis = np.asarray(thruster["axis"], dtype=float)
        jet = next(k for k, v in JET.items() if np.dot(v, axis) < -0.5)
        pi_motor = motor["pi_motor"][i]
        print(f"\nT{i + 1}: should run and blow its jet {JET_NAMES[jet]}.")
        # Positive force along +axis: percent sign is polarity * forward_sign.
        command = percent * motor["polarity"][i] * thruster["forward_sign"]
        spin(pi_motor, command)
        if ask_again("  Did it? y/n ", ["y", "n"], lambda: spin(pi_motor, command), read) == "n":
            failures.append(f"T{i + 1}")
    return failures


def dir_line(pi_motor, percent, set_high, levels):
    """One line on the DIR pin of a spinning motor: what was set and what the pin reads."""
    from .. import motor_control as mc
    pin, header = mc.DIRECTION_PINS[pi_motor - 1], mc.DIRECTION_HEADER_PINS[pi_motor - 1]
    want = "HIGH" if percent > 0 else "LOW"
    measured = levels.get(pin) if levels else None
    text = f"  DIR GPIO{pin} (header pin {header}): wanted {want}, set {'HIGH' if set_high else 'LOW'}, measured "
    text += "?" if measured is None else measured[1].upper()
    if (set_high != (percent > 0)) or (measured is not None and (measured[1] == "hi") != (percent > 0)):
        text += f"  <- the pin is not {want}: check that wire for a short to ground or a wrong header pin"
    return text


def hardware_spin(controller, seconds, read_levels=None):
    from .. import motor_control as mc
    read_levels = read_levels or mc.read_pin_levels

    def spin(pi_motor, percent):
        speeds = [0] * 6
        speeds[pi_motor - 1] = int(percent)
        controller.set_speeds(speeds)
        time.sleep(min(0.3, seconds))
        try:
            levels = read_levels()
        except Exception:
            levels = None
        print(dir_line(pi_motor, percent, bool(controller.outputs[pi_motor - 1].value), levels))
        time.sleep(max(0.0, seconds - 0.3))
        controller.set_speeds([0] * 6)
    return spin


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", help="existing vehicle parameters to start from (default: estimates)")
    parser.add_argument("--output", help="new parameters file to write the motor map into")
    parser.add_argument("--verify", metavar="PARAMS", help="spin each thruster by label using this file's map")
    parser.add_argument("--percent", type=int, default=30, help="spin speed, 10-50 (default 30)")
    parser.add_argument("--seconds", type=float, default=2.0, help="spin time, 0.5-5 s (default 2)")
    parser.add_argument("--bus", type=int, default=1)
    parser.add_argument("--gpiochip", type=int)
    parser.add_argument("--pwm-map", help="ESP32 PWM channels for Pi motors 1-6, as in motor_control.py")
    args = parser.parse_args(argv)
    if not 10 <= args.percent <= 50 or not 0.5 <= args.seconds <= 5:
        parser.error("--percent must be 10-50 and --seconds 0.5-5")
    if not args.verify and not args.output:
        parser.error("give --output to identify, or --verify to check a saved map")

    from .. import motor_control as mc
    try:
        from gpiozero import DigitalOutputDevice
        from smbus2 import SMBus, i2c_msg
    except ImportError:
        print("Install dependencies: sudo apt install python3-gpiozero python3-smbus2", file=sys.stderr)
        return 1
    pwm_map = mc.parse_pwm_map(args.pwm_map) if args.pwm_map else mc.DEFAULT_PWM_MAP
    print("Keep hands and cables clear of every propeller. Ctrl-C stops all motors.")
    pin_factory = mc.make_gpio_factory(args.gpiochip)
    try:
        with SMBus(args.bus) as bus:
            controller = mc.MotorController(mc.I2CPwm(bus, i2c_msg, mc.I2C_ADDRESS, pwm_map),
                                            mc.make_output_factory(pin_factory, DigitalOutputDevice))
            try:
                spin = hardware_spin(controller, args.seconds)
                if args.verify:
                    failures = verify(spin, P.load(args.verify), percent=args.percent)
                    print("\nAll six match the diagram." if not failures else
                          "\nWrong: " + ", ".join(failures) + ". Run identification again.")
                    return 1 if failures else 0
                params = P.load(args.params) if args.params else P.make_params()
                result = analyse(identify(spin, percent=args.percent, review=True, thrusters=params["thrusters"]), params["thrusters"])
                if not result.complete:
                    print("\nNo file written. Problems:\n  " + "\n  ".join(result.problems))
                    return 1
                P.save(apply_to_params(params, result), args.output, overwrite=True)
                print(f"\nWrote {args.output}.")
                print("  " + ", ".join(f"T{i + 1}=Pi motor {m} ({'+' if p > 0 else '-'})"
                                       for i, (m, p) in enumerate(zip(result.pi_motor, result.polarity))))
                print(f"Check it with: --verify {args.output}")
                return 0
            finally:
                controller.close()
    except KeyboardInterrupt:
        print("\nStopped.")
        return 1
    finally:
        pin_factory.close()


if __name__ == "__main__":
    sys.exit(main())
