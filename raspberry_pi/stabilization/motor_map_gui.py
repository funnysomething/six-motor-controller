"""Window for finding which Pi motor drives which thruster after rewiring, and saving the map.

    python3 -m raspberry_pi.stabilization.motor_map_gui
    python3 -m raspberry_pi.stabilization.motor_map_gui --files motors.json imu.json vehicle.json
    python3 -m raspberry_pi.stabilization.motor_map_gui --simulate      no hardware, to try the window

Run it on the Pi, in the folder that holds the parameters files, with the
vehicle in water or held with every propeller clear of hands and cables. Stop
controlsd, stab_gui and motor_control.py first: they use the same I2C bus and
DIR pins.

1. Identify. Each Pi motor row has a + and a - button that spin that motor
   alone for the seconds set. After each spin, pick which thruster ran and
   which way its water jet went. The vehicle is pushed the opposite way.
2. Check. The problems list updates with every answer. Save stays off until
   all six motors are answered without problems.
3. Verify. Each thruster's Test button spins it, through the new map, so it
   pushes along its own axis. The label beside it says where the jet should go.
4. Save. Writes motor.pi_motor and motor.polarity into every ticked file and
   sets motor.map_verified. Every other section stays as it was. Each file is
   copied to <name>.before-remap-<date>-<time> first.

Space or Escape stops every motor.
"""

import argparse
import copy
import json
import os
import queue
import sys
import threading
import time

import numpy as np

from . import params as P
from .identify_motors import JET, JET_NAMES, Observation, analyse

THRUSTER_NAMES = ("T1 starboard surge", "T2 port surge", "T3 front starboard vertical",
                  "T4 front port vertical", "T5 aft vertical", "T6 sideways")
DEFAULT_FILES = ("motors.json", "imu.json", "vehicle.json")

# Combobox text to answer. Thruster answers follow Observation.thruster: 1-6, 0 none, -1 several.
UNANSWERED = "?"
THRUSTER_CHOICES = {UNANSWERED: None, **{name: i + 1 for i, name in enumerate(THRUSTER_NAMES)},
                    "none ran": 0, "more than one ran": -1}
JET_CHOICES = {UNANSWERED: None, **{JET_NAMES[k]: k for k in ("f", "b", "p", "s", "u", "d")},
               "could not tell": "?"}


# Logic, without Tk or hardware ---------------------------------------------------------

def check(answers, thrusters):
    """(Result, problems) for answers {pi_motor: (thruster, jet_positive, jet_negative)}.

    A motor with any answer missing is listed as pending. While a motor is
    pending, "Tn never ran" is left out, because that motor may be the one.
    """
    observations, pending = [], []
    for m in range(1, 7):
        thruster, jet_positive, jet_negative = answers.get(m, (None, None, None))
        if thruster is None:
            pending.append(f"Pi motor {m}: spin it and pick the thruster that ran.")
        elif thruster <= 0:
            observations.append(Observation(m, thruster))
        elif jet_positive is None or jet_negative is None:
            pending.append(f"Pi motor {m} (T{thruster}): spin it + and - and pick where the jet went each time.")
        else:
            observations.append(Observation(m, thruster, jet_positive, jet_negative))
    result = analyse(observations, thrusters)
    problems = [p for p in result.problems if not (pending and p.endswith("never ran."))]
    if pending:
        result.problems.append("answers missing")
    return result, pending + problems


def verify_command(params_like, thruster_index, percent):
    """(pi_motor, signed percent) that pushes thruster T(index+1) along its +axis under a map."""
    motor, thruster = params_like["motor"], params_like["thrusters"][thruster_index]
    return motor["pi_motor"][thruster_index], int(percent * motor["polarity"][thruster_index]
                                                  * thruster["forward_sign"])


def expected_jet(thruster):
    """Where the water jet goes when the thruster pushes along +axis."""
    axis = np.asarray(thruster["axis"], dtype=float)
    return next(JET_NAMES[k] for k, v in JET.items() if np.dot(v, axis) < -0.5)


def remap(data, result):
    """Copy of one parameters file's JSON with the new motor map. Other values stay as they were.

    imu.mag_motor_comp multiplies each thruster's signed Pi percent, so a
    thruster whose polarity changes has its column negated: the same physical
    current then gives the same correction.
    """
    if not result.complete:
        raise ValueError("Motor map incomplete")
    data = copy.deepcopy(data)
    motor = data.setdefault("motor", {})
    old_polarity = motor.get("polarity") or [1] * 6
    comp = (data.get("imu") or {}).get("mag_motor_comp")
    if comp:
        for i in range(6):
            if old_polarity[i] != result.polarity[i]:
                for row in comp:
                    row[i] = -row[i]
    motor["pi_motor"] = list(result.pi_motor)
    motor["polarity"] = list(result.polarity)
    motor["map_verified"] = True
    P.make_params(data)  # raises if the result would not load
    return data


def read_map(path):
    """(pi_motor, polarity) saved in a parameters file, or None when it is missing or unreadable."""
    try:
        with open(path) as handle:
            motor = json.load(handle)["motor"]
        return list(motor["pi_motor"]), list(motor["polarity"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_map(paths, result, stamp=None):
    """Write the map into every file in `paths`, after backing each one up. Returns the backups.

    Every file is read and checked before any is written, so a bad file
    leaves all of them unchanged.
    """
    stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
    updated = []
    for path in paths:
        with open(path) as handle:
            data = json.load(handle)
        if data.get("schema") != P.SCHEMA:
            raise ValueError(f"{path}: schema {data.get('schema')!r}, expected {P.SCHEMA}")
        updated.append((path, remap(data, result)))
    backups = []
    for path, data in updated:
        backup = f"{path}.before-remap-{stamp}"
        with open(path) as source, open(backup, "w") as target:
            target.write(source.read())
        temporary = path + ".tmp"
        with open(temporary, "w") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
        backups.append(backup)
    return backups


def map_text(pi_motor, polarity):
    return "  ".join(f"T{i + 1}=M{m}{'+' if p > 0 else '-'}" for i, (m, p) in enumerate(zip(pi_motor, polarity)))


# Hardware ---------------------------------------------------------------------------

class Spinner:
    """Runs one motor at a time on a worker thread, so the window stays live and Stop works."""

    def __init__(self, controller, log, read_levels=None):
        self.controller = controller
        self.log = log
        self.read_levels = read_levels
        self.stop_event = threading.Event()
        self.thread = None
        self.active = None  # Pi motor spinning now

    @property
    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def spin(self, pi_motor, percent, seconds, label=""):
        if self.busy:
            self.log("A motor is already spinning; wait or press Stop.")
            return False
        self.stop_event.clear()
        self.active = pi_motor
        self.thread = threading.Thread(target=self._run, args=(pi_motor, int(percent), seconds, label), daemon=True)
        self.thread.start()
        return True

    def _run(self, pi_motor, percent, seconds, label):
        speeds = [0] * 6
        speeds[pi_motor - 1] = percent
        try:
            self.log(f"Pi motor {pi_motor} at {percent:+d}% for {seconds:.1f} s{label}")
            self.controller.set_speeds(speeds)
            if self.read_levels and not self.stop_event.wait(min(0.3, seconds)):
                from .identify_motors import dir_line
                try:
                    levels = self.read_levels()
                except Exception:
                    levels = None
                self.log(dir_line(pi_motor, percent, bool(self.controller.outputs[pi_motor - 1].value), levels))
            self.stop_event.wait(seconds)
        except Exception as error:
            self.log(f"Motor command failed: {error}")
        finally:
            try:
                self.controller.set_speeds([0] * 6)
            except Exception as error:
                self.log(f"Could not stop the motors: {error}")
            self.active = None

    def stop(self):
        self.stop_event.set()
        try:
            self.controller.set_speeds([0] * 6)
        except Exception as error:
            self.log(f"Could not stop the motors: {error}")

    def close(self):
        self.stop()
        if self.thread is not None:
            self.thread.join(timeout=3)


class SimulatedController:
    """Stands in for MotorController with --simulate: records commands, drives nothing."""

    class _Pin:
        value = 0

    def __init__(self):
        self.outputs = [self._Pin() for _ in range(6)]
        self.speeds = [0] * 6

    def set_speeds(self, values):
        self.speeds = list(values)
        for pin, value in zip(self.outputs, values):
            pin.value = int(value > 0)

    def close(self):
        self.speeds = [0] * 6


def open_hardware(args, stack):
    """MotorController on the real bus and pins. Cleanup goes on `stack`."""
    from .. import motor_control as mc
    from gpiozero import DigitalOutputDevice
    from smbus2 import SMBus, i2c_msg
    pwm_map = mc.parse_pwm_map(args.pwm_map) if args.pwm_map else mc.DEFAULT_PWM_MAP
    pin_factory = mc.make_gpio_factory(args.gpiochip)
    stack.callback(pin_factory.close)
    bus = stack.enter_context(SMBus(args.bus))
    controller = mc.MotorController(mc.I2CPwm(bus, i2c_msg, mc.I2C_ADDRESS, pwm_map),
                                    mc.make_output_factory(pin_factory, DigitalOutputDevice))
    stack.callback(controller.close)
    return controller, mc.read_pin_levels


# Window -----------------------------------------------------------------------------

# Top view for the diagram: body X forward is up the canvas, Y starboard is right.
DIAGRAM_SCALE = 900  # pixels per metre
DIAGRAM_SIZE = (300, 340)
# T6 sits under the centre; draw it a little aft so it does not cover the hull centre mark.
DIAGRAM_NUDGE = {6: (-0.05, 0.0)}


def run_gui(args, controller, read_levels):
    import tkinter as tk
    from tkinter import messagebox, ttk

    params = P.load(args.files[0]) if args.files and read_map(args.files[0]) else P.make_params()
    thrusters = params["thrusters"]
    messages = queue.Queue()
    spinner = Spinner(controller, messages.put, read_levels)

    root = tk.Tk()
    root.title("Motor map" + ("  (simulated, no motors)" if args.simulate else ""))
    outer = ttk.Frame(root, padding=8)
    outer.grid(sticky="nsew")
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)
    outer.columnconfigure(1, weight=1)

    ttk.Label(outer, text="Keep hands and cables clear of every propeller. Space or Escape stops all motors.",
              foreground="#b00020").grid(row=0, column=0, columnspan=2, sticky="w")

    # Speed, time, stop.
    settings = ttk.Frame(outer)
    settings.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 6))
    percent_var = tk.IntVar(value=args.percent)
    seconds_var = tk.DoubleVar(value=args.seconds)
    ttk.Label(settings, text="Speed %").grid(row=0, column=0)
    ttk.Spinbox(settings, from_=10, to=50, increment=5, width=5, textvariable=percent_var).grid(row=0, column=1, padx=4)
    ttk.Label(settings, text="Seconds").grid(row=0, column=2)
    ttk.Spinbox(settings, from_=0.5, to=5, increment=0.5, width=5, textvariable=seconds_var).grid(row=0, column=3, padx=4)
    tk.Button(settings, text="STOP ALL", bg="#d32f2f", fg="white", activebackground="#b71c1c",
              font=("TkDefaultFont", 11, "bold"), command=spinner.stop).grid(row=0, column=4, padx=12)

    def spin_settings():
        try:
            percent = int(percent_var.get())
            seconds = float(seconds_var.get())
        except (tk.TclError, ValueError):
            log("Speed and seconds must be numbers.")
            return None
        if not 10 <= percent <= 50 or not 0.5 <= seconds <= 5:
            log("Speed must be 10-50% and seconds 0.5-5.")
            return None
        return percent, seconds

    # Step 1: one row per Pi motor.
    identify = ttk.LabelFrame(outer, text="1. Identify: spin each Pi motor, then say what you saw", padding=6)
    identify.grid(row=2, column=0, columnspan=2, sticky="ew")
    for column, heading in enumerate(("Pi motor", "Spin", "", "Thruster that ran", "Jet on +", "Jet on -")):
        ttk.Label(identify, text=heading, font=("TkDefaultFont", 9, "bold")).grid(row=0, column=column, padx=3, sticky="w")
    rows = {}
    for m in range(1, 7):
        thruster_var, plus_var, minus_var = (tk.StringVar(value=UNANSWERED) for _ in range(3))
        rows[m] = (thruster_var, plus_var, minus_var)
        ttk.Label(identify, text=f"Pi motor {m}").grid(row=m, column=0, sticky="w")
        for column, sign in ((1, 1), (2, -1)):
            ttk.Button(identify, text="+ spin" if sign > 0 else "- spin", width=7,
                       command=lambda m=m, sign=sign: spin_pi(m, sign)).grid(row=m, column=column, padx=2, pady=1)
        ttk.Combobox(identify, textvariable=thruster_var, values=list(THRUSTER_CHOICES), state="readonly",
                     width=26).grid(row=m, column=3, padx=3)
        for column, var in ((4, plus_var), (5, minus_var)):
            ttk.Combobox(identify, textvariable=var, values=list(JET_CHOICES), state="readonly",
                         width=13).grid(row=m, column=column, padx=3)
        for var in (thruster_var, plus_var, minus_var):
            var.trace_add("write", lambda *_: refresh_result())
    ttk.Button(identify, text="Clear answers", command=lambda: clear_answers()).grid(row=7, column=0, pady=(6, 0), sticky="w")

    def spin_pi(m, sign):
        values = spin_settings()
        if values:
            spinner.spin(m, sign * values[0], values[1])

    def answers():
        return {m: (THRUSTER_CHOICES[t.get()], JET_CHOICES[p.get()], JET_CHOICES[n.get()])
                for m, (t, p, n) in rows.items()}

    def clear_answers():
        for variables in rows.values():
            for var in variables:
                var.set(UNANSWERED)

    # Diagram.
    diagram = ttk.LabelFrame(outer, text="Thrusters, top view (nose up)", padding=4)
    diagram.grid(row=3, column=0, sticky="nw", pady=(8, 0))
    canvas = tk.Canvas(diagram, width=DIAGRAM_SIZE[0], height=DIAGRAM_SIZE[1], background="white",
                       highlightthickness=0)
    canvas.grid()
    shapes = {}

    def to_canvas(x, y):
        return DIAGRAM_SIZE[0] / 2 + y * DIAGRAM_SCALE, DIAGRAM_SIZE[1] / 2 - x * DIAGRAM_SCALE

    def draw_diagram():
        hx, hy = 0.15, 0.085
        x0, y0 = to_canvas(hx + 0.04, -hy)
        x1, y1 = to_canvas(-hx - 0.02, hy)
        canvas.create_rectangle(x0, y0, x1, y1, outline="#90a4ae", width=2)
        nx, ny = to_canvas(hx + 0.09, 0)
        canvas.create_text(nx, ny + 4, text="NOSE", fill="#607d8b")
        for i, thruster in enumerate(thrusters):
            t = i + 1
            dx, dy = DIAGRAM_NUDGE.get(t, (0.0, 0.0))
            cx, cy = to_canvas(thruster["position"][0] + dx, thruster["position"][1] + dy)
            axis = thruster["axis"]
            if abs(axis[2]) > 0.5:
                shape = canvas.create_oval(cx - 16, cy - 16, cx + 16, cy + 16, fill="#eceff1", outline="#455a64", width=2)
                canvas.create_text(cx, cy - 1, text=f"T{t}", font=("TkDefaultFont", 10, "bold"))
                canvas.create_text(cx, cy + 24, text="up/down", fill="#607d8b", font=("TkDefaultFont", 8))
            else:
                w, h = (11, 24) if abs(axis[0]) > 0.5 else (24, 11)
                shape = canvas.create_rectangle(cx - w, cy - h, cx + w, cy + h, fill="#eceff1",
                                                outline="#455a64", width=2)
                canvas.create_text(cx, cy, text=f"T{t}", font=("TkDefaultFont", 10, "bold"))
                note = "fwd/back" if abs(axis[0]) > 0.5 else "sideways"
                canvas.create_text(cx, cy + h + 9, text=note, fill="#607d8b", font=("TkDefaultFont", 8))
            tag = canvas.create_text(cx, cy - 34 if abs(axis[2]) > 0.5 or abs(axis[0]) > 0.5 else cy - 22,
                                     text="", fill="#1565c0", font=("TkDefaultFont", 9, "bold"))
            shapes[t] = (shape, tag)

    draw_diagram()

    # Step 2: problems. Step 3: verify. Step 4: save.
    right = ttk.Frame(outer)
    right.grid(row=3, column=1, sticky="nsew", padx=(10, 0), pady=(8, 0))
    right.columnconfigure(0, weight=1)

    problems_box = ttk.LabelFrame(right, text="2. Check", padding=6)
    problems_box.grid(row=0, column=0, sticky="ew")
    problems_var = tk.StringVar()
    ttk.Label(problems_box, textvariable=problems_var, wraplength=520, justify="left").grid(sticky="w")

    verify_box = ttk.LabelFrame(right, text="3. Verify: each Test should push the vehicle along that thruster's axis",
                                padding=6)
    verify_box.grid(row=1, column=0, sticky="ew", pady=(8, 0))
    verify_buttons = []
    for i, thruster in enumerate(thrusters):
        button = ttk.Button(verify_box, text=f"Test T{i + 1}", width=8, command=lambda i=i: test_thruster(i))
        button.grid(row=i, column=0, padx=2, pady=1)
        verify_buttons.append(button)
        ttk.Label(verify_box, text=f"{THRUSTER_NAMES[i]}: jet should go {expected_jet(thruster)}").grid(
            row=i, column=1, sticky="w", padx=4)

    files_box = ttk.LabelFrame(right, text="4. Save the new map into the ticked files", padding=6)
    files_box.grid(row=2, column=0, sticky="ew", pady=(8, 0))
    file_rows = []
    for row, path in enumerate(args.files):
        var = tk.BooleanVar(value=os.path.exists(path))
        box = ttk.Checkbutton(files_box, text=path, variable=var)
        box.grid(row=row, column=0, sticky="w")
        text = tk.StringVar()
        ttk.Label(files_box, textvariable=text, foreground="#555").grid(row=row, column=1, sticky="w", padx=6)
        file_rows.append((path, var, box, text))
    new_map_var = tk.StringVar()
    ttk.Label(files_box, textvariable=new_map_var, foreground="#1565c0").grid(
        row=len(args.files), column=0, columnspan=2, sticky="w", pady=(4, 0))
    save_button = ttk.Button(files_box, text="Save map", command=lambda: save())
    save_button.grid(row=len(args.files) + 1, column=0, sticky="w", pady=(6, 0))

    def refresh_files():
        for path, var, box, text in file_rows:
            saved = read_map(path)
            if saved is None:
                var.set(False)
                box.state(["disabled"])
                text.set("not found" if not os.path.exists(path) else "unreadable")
            else:
                box.state(["!disabled"])
                text.set("now: " + map_text(*saved))

    # Log.
    log_box = tk.Text(outer, height=8, state="disabled", wrap="word")
    log_box.grid(row=4, column=0, columnspan=2, sticky="nsew", pady=(8, 0))
    outer.rowconfigure(4, weight=1)

    def log(line):
        log_box.configure(state="normal")
        log_box.insert("end", time.strftime("%H:%M:%S ") + line + "\n")
        log_box.see("end")
        log_box.configure(state="disabled")

    state = {"result": None}

    def refresh_result():
        result, problems = check(answers(), thrusters)
        state["result"] = result
        problems_var.set("No problems. Test each thruster, then save." if result.complete
                         else "\n".join(problems))
        new_map_var.set("new: " + map_text(result.pi_motor, result.polarity) if result.complete else "")
        save_button.state(["!disabled"] if result.complete else ["disabled"])
        for button in verify_buttons:
            button.state(["!disabled"] if result.complete else ["disabled"])
        for t, (_shape, tag) in shapes.items():
            m = result.pi_motor[t - 1]
            polarity = result.polarity[t - 1]
            canvas.itemconfigure(tag, text="" if m is None else f"M{m}" + ("" if polarity is None else
                                                                          ("+" if polarity > 0 else "-")))

    def current_map():
        result = state["result"]
        return {"motor": {"pi_motor": result.pi_motor, "polarity": result.polarity}, "thrusters": thrusters}

    def test_thruster(i):
        values = spin_settings()
        if values and state["result"] is not None and state["result"].complete:
            pi_motor, command = verify_command(current_map(), i, values[0])
            spinner.spin(pi_motor, command, values[1],
                         label=f" (T{i + 1}: jet should go {expected_jet(thrusters[i])})")

    def save():
        result = state["result"]
        paths = [path for path, var, _box, _text in file_rows if var.get()]
        if not result or not result.complete:
            return
        if not paths:
            log("Tick at least one file to save into.")
            return
        if not messagebox.askyesno("Save motor map", "Write\n  " + map_text(result.pi_motor, result.polarity)
                                   + "\ninto " + ", ".join(paths) + "?\nEach file is backed up first."):
            return
        try:
            backups = save_map(paths, result)
        except (OSError, ValueError) as error:
            log(f"Nothing saved: {error}")
            return
        log("Saved into " + ", ".join(paths) + ". Backups: " + ", ".join(backups))
        refresh_files()

    def highlight():
        while True:
            try:
                log(messages.get_nowait())
            except queue.Empty:
                break
        result = state["result"]
        active = spinner.active
        for t, (shape, _tag) in shapes.items():
            lit = active is not None and result is not None and result.pi_motor[t - 1] == active
            canvas.itemconfigure(shape, fill="#ffca28" if lit else "#eceff1")
        root.after(100, highlight)

    def quit_all():
        spinner.close()
        root.destroy()

    for key in ("<space>", "<Escape>"):
        root.bind_all(key, lambda _event: spinner.stop())
    root.protocol("WM_DELETE_WINDOW", quit_all)
    refresh_files()
    refresh_result()
    log("Spin a Pi motor with + or -, then pick the thruster and the jet direction in its row.")
    highlight()
    try:
        root.mainloop()
    finally:
        spinner.close()


def main(argv=None):
    import contextlib
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", nargs="+", default=list(DEFAULT_FILES),
                        help="parameters files to save the map into (default: motors.json imu.json vehicle.json)")
    parser.add_argument("--percent", type=int, default=30, help="starting spin speed, 10-50 (default 30)")
    parser.add_argument("--seconds", type=float, default=2.0, help="starting spin time, 0.5-5 s (default 2)")
    parser.add_argument("--simulate", action="store_true", help="no motors: try the window on any computer")
    parser.add_argument("--bus", type=int, default=1)
    parser.add_argument("--gpiochip", type=int)
    parser.add_argument("--pwm-map", help="ESP32 PWM channels for Pi motors 1-6, as in motor_control.py")
    args = parser.parse_args(argv)
    if not 10 <= args.percent <= 50 or not 0.5 <= args.seconds <= 5:
        parser.error("--percent must be 10-50 and --seconds 0.5-5")

    with contextlib.ExitStack() as stack:
        if args.simulate:
            controller, read_levels = SimulatedController(), None
        else:
            try:
                controller, read_levels = open_hardware(args, stack)
            except ImportError:
                print("Install dependencies: sudo apt install python3-gpiozero python3-smbus2", file=sys.stderr)
                return 1
        try:
            run_gui(args, controller, read_levels)
        except KeyboardInterrupt:
            controller.set_speeds([0] * 6)
    return 0


if __name__ == "__main__":
    sys.exit(main())
