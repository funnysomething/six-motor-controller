"""Window for running the stabilization, changing mode, and tuning each thruster live.

    python3 -m raspberry_pi.stabilization.runtime.stab_gui                     starts in tilt mode
    python3 -m raspberry_pi.stabilization.runtime.stab_gui --mode manual
    python3 -m raspberry_pi.stabilization.runtime.stab_gui --connect 100.112.131.13

It starts controlsd and talks to it over its command port. Pick a mode and
press Start / restart to run controlsd again in that mode; every start logs
to logs/<mode>-<date>-<time>.jsonl. Without --connect it must run on the Pi.
With --connect it attaches to a controlsd already running there, and Start is
off.

Modes: tilt, height with or without sonar, attitude hold without sonar,
bench, and manual. In manual mode each thruster runs at the percent on its
manual slider for the seconds given, each time you press Run manual, then
stops; positive lifts the vehicle for T3, T4 and T5, pushes forward for T1
and T2, and pushes to starboard for T6.

Each thrust factor slider changes motor.water_scale while the PID loop runs: a
lower factor tells the controller that thruster is weaker, so it sends it more
PWM. Save writes the factors to the parameters file and to motors.json.
"""

import argparse
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time

THRUSTER_NAMES = ("T1 starboard surge", "T2 port surge", "T3 front starboard vertical",
                  "T4 front port vertical", "T5 aft vertical", "T6 sideways")
SCALE_RANGE = (0.2, 2.0)
POLL_S = 0.2


class Link:
    """Line protocol client for the controlsd command port, safe to use from one worker thread."""

    def __init__(self, host, port):
        self.host, self.port = host, port
        self.sock = self.reader = None

    def ask(self, line):
        if self.sock is None:
            self.sock = socket.create_connection((self.host, self.port), timeout=2.0)
            self.reader = self.sock.makefile("r")
        try:
            self.sock.sendall((line + "\n").encode())
            reply = self.reader.readline()
            if not reply:
                raise OSError("controlsd closed the connection")
            return reply.strip()
        except OSError:
            self.close()
            raise

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = self.reader = None


class Controller:
    """Starts controlsd (unless connecting) and runs its commands off the Tk thread."""

    def __init__(self, args, extra):
        self.args, self.extra = args, extra
        self.host = args.connect or "127.0.0.1"
        self.process = None
        self.output = queue.Queue()  # lines for the log box
        self.requests = queue.Queue()  # (line, callback)
        self.status = None
        self.error = ""
        self.link = Link(self.host, args.port)
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    def start(self, options, params_path=None):
        """options: controlsd arguments for the mode, such as ["--mode", "tilt"]."""
        if self.args.connect:
            return
        command = [sys.executable, "-u", "-m", "raspberry_pi.stabilization.runtime.controlsd",
                   "--params", params_path or self.args.params, "--port", str(self.args.port)] + options + self.extra
        self.output.put("$ " + " ".join(command[2:]))
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=self._read_output, args=(self.process,), daemon=True).start()

    def _read_output(self, process):
        for text in process.stdout:
            self.output.put(text.rstrip())
        self.output.put(f"controlsd exited with code {process.wait()}")

    def running(self):
        return self.args.connect or (self.process is not None and self.process.poll() is None)

    def stop(self, wait=5.0):
        if self.process is None:
            return
        if self.process.poll() is None:
            stopper = Link(self.host, self.args.port)  # the worker thread owns self.link
            try:
                stopper.ask("stop")
            except OSError:
                self.process.terminate()
            finally:
                stopper.close()
            try:
                self.process.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=wait)
        self.process = None

    def send(self, line, callback=None):
        self.requests.put((line, callback))

    def _work(self):
        next_poll = 0.0
        while True:
            try:
                line, callback = self.requests.get(timeout=0.05)
            except queue.Empty:
                line = callback = None
            try:
                if line is not None:
                    reply = self.link.ask(line)
                    if callback:
                        callback(reply)
                    else:
                        self.output.put(f"{line}: {reply}")
                if time.monotonic() >= next_poll:
                    next_poll = time.monotonic() + POLL_S
                    self.status = json.loads(self.link.ask("status"))
                    self.error = ""
            except (OSError, ValueError) as error:
                self.status = None
                self.error = f"no link to controlsd on {self.host}:{self.args.port}: {error}"
                if line is not None:
                    self.output.put(f"{line}: not sent, {error}")
                time.sleep(0.3)


def save_scales(paths, scales):
    """Write motor.water_scale into each existing parameters file, keeping a backup."""
    written = []
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path) as handle:
            data = json.load(handle)
        shutil.copyfile(path, path + ".before-scale-gui")
        data["motor"]["water_scale"] = [round(v, 3) for v in scales]
        with open(path, "w") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
        written.append(path)
    return written


# Window label: (controlsd mode, extra options, what it does).
MODES = {
    "tilt": ("tilt", [], "holds roll and pitch on T3, T4, T5; no sonar; 80% cap"),
    "height, no sonar": ("height", ["--no-sonar"], "holds level and depth from the IMU on T3, T4, T5"),
    "height, sonar": ("height", [], "holds level and height on the down sonar, T3, T4, T5"),
    "hold attitude, no sonar": ("hold", ["--no-sonar"], "holds roll, pitch and heading on every thruster"),
    "bench": ("bench", [], "out of water: pushes back against hand movements"),
    "manual": ("manual", [], "each thruster at the percent set, for the seconds set, per Run"),
}


def mode_options(label, seconds, max_percent, buoyancy):
    """controlsd arguments for a window label and its fields; ValueError on a bad field."""
    mode, options, _ = MODES[label]
    options = ["--mode", mode] + list(options) + ["--hold-seconds", str(float(seconds))]
    if max_percent.strip():
        options += ["--max-percent", str(float(max_percent))]
    if mode == "height" and buoyancy.strip():
        options += ["--buoyancy", str(float(buoyancy))]
    return options


def run_gui(args, extra):
    import tkinter as tk
    from tkinter import ttk

    controller = Controller(args, extra)
    try:
        with open(args.params) as handle:
            scales = list(json.load(handle)["motor"]["water_scale"])
    except (OSError, KeyError, ValueError):
        scales = [1.0] * 6  # replaced by the running controller's values once it answers
    synced = [False]

    root = tk.Tk()
    root.title("Stabilization")
    top = ttk.Frame(root, padding=8)
    top.grid(sticky="nsew")
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)

    # Mode and run settings ---------------------------------------------------
    setup = ttk.LabelFrame(top, text="Mode: pick one and press Start, which restarts the controller", padding=6)
    setup.grid(row=0, column=0, sticky="ew")
    mode_var = tk.StringVar(value=args.start_mode)
    seconds_var = tk.StringVar(value=str(args.hold_seconds if args.start_mode != "manual" else 5))
    max_var = tk.StringVar(value="")
    buoyancy_var = tk.StringVar(value="-0.6")
    about = tk.StringVar(value=MODES[args.start_mode][2])
    ttk.Label(setup, text="Mode").grid(row=0, column=0, sticky="w")
    picker = ttk.Combobox(setup, textvariable=mode_var, values=list(MODES), state="readonly", width=24)
    picker.grid(row=0, column=1, padx=4)
    picker.bind("<<ComboboxSelected>>", lambda _e: about.set(MODES[mode_var.get()][2]))
    ttk.Label(setup, text="Seconds").grid(row=0, column=2, sticky="w")
    ttk.Entry(setup, textvariable=seconds_var, width=7).grid(row=0, column=3, padx=4)
    ttk.Label(setup, text="Max %").grid(row=0, column=4, sticky="w")
    ttk.Entry(setup, textvariable=max_var, width=5).grid(row=0, column=5, padx=4)
    ttk.Label(setup, text="Buoyancy N (height)").grid(row=0, column=6, sticky="w")
    ttk.Entry(setup, textvariable=buoyancy_var, width=6).grid(row=0, column=7, padx=4)
    ttk.Label(setup, textvariable=about).grid(row=1, column=0, columnspan=8, sticky="w")
    ttk.Label(setup, text="Seconds: how long HOLD lasts, or how long each manual Run lasts. "
                         "Max % blank: 80 in tilt, else 50.").grid(row=2, column=0, columnspan=8, sticky="w")

    state = tk.StringVar(value="starting")
    attitude = tk.StringVar(value="")
    ttk.Label(top, textvariable=state, font=("TkDefaultFont", 12, "bold")).grid(row=1, column=0, sticky="w", pady=(6, 0))
    ttk.Label(top, textvariable=attitude, font=("TkFixedFont", 11)).grid(row=2, column=0, sticky="w")
    buttons = ttk.Frame(top)
    buttons.grid(row=3, column=0, sticky="w", pady=6)

    # Thruster table ------------------------------------------------------------
    table = ttk.LabelFrame(top, text="Thrusters", padding=6)
    table.grid(row=4, column=0, sticky="nsew")
    headings = ("Thruster", "Thrust factor (lower sends more PWM)", "", "Manual % (+ lifts, forward, starboard)", "",
                "Force", "Sent")
    for column, title in enumerate(headings):
        ttk.Label(table, text=title).grid(row=0, column=column, sticky="w", padx=4)
    scale_vars, manual_vars, force_vars, sent_vars = [], [], [], []

    def send_scale(index):
        value = round(scale_vars[index].get(), 2)
        scale_vars[index].set(value)
        scales[index] = value
        controller.send(f"scale {index + 1} {value}")

    def send_manual(index):
        value = int(round(manual_vars[index].get()))
        manual_vars[index].set(value)
        controller.send(f"set {index + 1} {value}")

    for i, name in enumerate(THRUSTER_NAMES):
        ttk.Label(table, text=name).grid(row=i + 1, column=0, sticky="w", padx=4)
        var = tk.DoubleVar(value=scales[i])
        text = tk.StringVar(value=f"{scales[i]:.2f}")
        var.trace_add("write", lambda *_, v=var, t=text: t.set(f"{v.get():.2f}"))
        slider = ttk.Scale(table, from_=SCALE_RANGE[0], to=SCALE_RANGE[1], variable=var, length=200)
        slider.grid(row=i + 1, column=1, padx=4)
        slider.bind("<ButtonRelease-1>", lambda _e, i=i: send_scale(i))
        ttk.Label(table, textvariable=text, width=5).grid(row=i + 1, column=2, sticky="w")
        manual = tk.DoubleVar(value=0)
        manual_text = tk.StringVar(value="+0%")
        manual.trace_add("write", lambda *_, v=manual, t=manual_text: t.set(f"{v.get():+.0f}%"))
        manual_slider = ttk.Scale(table, from_=-100, to=100, variable=manual, length=200)
        manual_slider.grid(row=i + 1, column=3, padx=4)
        manual_slider.bind("<ButtonRelease-1>", lambda _e, i=i: send_manual(i))
        ttk.Label(table, textvariable=manual_text, width=6).grid(row=i + 1, column=4, sticky="w")
        force, sent = tk.StringVar(value="-"), tk.StringVar(value="-")
        ttk.Label(table, textvariable=force, width=10, font=("TkFixedFont", 10)).grid(row=i + 1, column=5, sticky="w")
        ttk.Label(table, textvariable=sent, width=6, font=("TkFixedFont", 10)).grid(row=i + 1, column=6, sticky="w")
        scale_vars.append(var)
        manual_vars.append(manual)
        force_vars.append(force)
        sent_vars.append(sent)

    logbox = tk.Text(top, height=10, width=110, state="disabled")
    logbox.grid(row=5, column=0, sticky="nsew", pady=(8, 0))
    top.rowconfigure(5, weight=1)
    top.columnconfigure(0, weight=1)

    def log(text):
        logbox.configure(state="normal")
        logbox.insert("end", text + "\n")
        logbox.see("end")
        logbox.configure(state="disabled")

    def start():
        if args.connect:
            log("Start works only when this window started controlsd; it is attached to another one.")
            return
        try:
            options = mode_options(mode_var.get(), seconds_var.get(), max_var.get(), buoyancy_var.get())
        except ValueError:
            log("Seconds, Max % and Buoyancy must be numbers (Max % may be blank).")
            return
        controller.stop()
        # Start from a copy of the parameters with the current thrust factors,
        # so they apply from the first step.
        os.makedirs("logs", exist_ok=True)
        path = os.path.join("logs", "stab-gui-params.json")
        with open(args.params) as handle:
            data = json.load(handle)
        data["motor"]["water_scale"] = [round(v, 3) for v in scales]
        with open(path, "w") as handle:
            json.dump(data, handle, indent=2)
        for var in manual_vars:
            var.set(0)
        synced[0] = False
        root.title(f"Stabilization: {mode_var.get()}")
        mode = MODES[mode_var.get()][0]
        options += ["--log", time.strftime(f"logs/{mode}-%Y%m%d-%H%M%S.jsonl")]
        controller.start(options, path)

    def run_manual():
        """Manual mode: send the seconds and every percent, then arm."""
        try:
            seconds = float(seconds_var.get())
        except ValueError:
            log("Seconds must be a number.")
            return
        controller.send(f"seconds {seconds}")
        for i, var in enumerate(manual_vars):
            controller.send(f"set {i + 1} {int(round(var.get()))}", callback=lambda _r: None)
        controller.send("arm")

    def zero_manual():
        for i, var in enumerate(manual_vars):
            var.set(0)
            controller.send(f"set {i + 1} 0", callback=lambda _r: None)

    def save():
        paths = [args.params] + ([] if os.path.abspath(args.params) == os.path.abspath("motors.json")
                                 else ["motors.json"])
        written = save_scales(paths, scales)
        log(f"Saved thrust factors {scales} to {', '.join(written)} (backups *.before-scale-gui)")

    def quit_all():
        controller.stop()
        root.destroy()

    for column, (label, action) in enumerate((
            ("Start / restart", start),
            ("Arm", lambda: controller.send("arm")),
            ("Run manual", run_manual),
            ("Abort (thrusters off)", lambda: controller.send("abort")),
            ("Zero manual %", zero_manual),
            ("Save thrust factors", save),
            ("Quit", quit_all))):
        ttk.Button(buttons, text=label, command=action).grid(row=0, column=column, padx=3)

    def refresh():
        while True:
            try:
                log(controller.output.get_nowait())
            except queue.Empty:
                break
        status = controller.status
        if status is None:
            state.set(controller.error or "waiting for controlsd ...")
            attitude.set("")
        else:
            if not synced[0] and status.get("water_scale"):
                synced[0] = True
                for i, value in enumerate(status["water_scale"]):
                    scales[i] = value
                    scale_vars[i].set(value)
            reason = f": {status['reason']}" if status.get("reason") else ""
            cap = status.get("max_percent")
            state.set(f"{status['mode']}{reason}" + (f"   (cap {cap:.0f}%)" if cap else ""))
            roll, pitch, yaw = status["rpy_deg"]
            attitude.set(f"roll {roll:+6.1f}   pitch {pitch:+6.1f}   heading {yaw:+7.1f} deg")
            forces = status.get("forces_N") or [None] * 6
            sent = [int(round(v)) for v in (status.get("thruster_sent_pct") or [0] * 6)]
            for i in range(6):
                force_vars[i].set("off" if forces[i] is None or forces[i] == 0 else f"{forces[i]:+.3f} N")
                sent_vars[i].set(f"{sent[i]:+d}%")
        root.after(100, refresh)

    root.protocol("WM_DELETE_WINDOW", quit_all)
    if args.connect:
        log(f"Attached to controlsd on {args.connect}:{args.port}; Start is off.")
    else:
        start()
    refresh()
    try:
        root.mainloop()
    finally:
        controller.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="imu.json", help="parameters file (default imu.json)")
    parser.add_argument("--mode", dest="start_mode", default="tilt", choices=list(MODES),
                        help="mode to start in (default tilt); the window can change it")
    parser.add_argument("--hold-seconds", type=float, default=3600.0,
                        help="how long HOLD lasts before DONE (default 3600); manual runs start at 5")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--connect", metavar="HOST",
                        help="attach to a controlsd already running on HOST instead of starting one")
    args, extra = parser.parse_known_args(argv)
    run_gui(args, extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
