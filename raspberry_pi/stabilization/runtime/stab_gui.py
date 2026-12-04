"""Window for running the stabilization and tuning each thruster's thrust factor live.

    python3 -m raspberry_pi.stabilization.runtime.stab_gui                 tilt hold, imu.json
    python3 -m raspberry_pi.stabilization.runtime.stab_gui --mode height --no-sonar --buoyancy -0.6
    python3 -m raspberry_pi.stabilization.runtime.stab_gui --connect 100.112.131.13

It starts controlsd with the mode and options given, which logs every step to
logs/, and talks to it over its command port. Without --connect it must run
on the Pi. With --connect it attaches to a controlsd already running there.

The window shows the mode, roll and pitch, and for each thruster its thrust
factor, the force asked for and the percent sent. Each thrust factor slider
changes motor.water_scale while the PID loop runs: a lower factor tells the
controller that thruster is weaker, so it sends it more PWM. Save writes the
factors to the parameters file and to motors.json. Arm starts a run, Abort
stops the thrusters, and Restart starts controlsd again with the current
factors, because a run cannot be armed again after an abort.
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

    def start(self, params_path=None):
        if self.args.connect:
            return
        command = [sys.executable, "-u", "-m", "raspberry_pi.stabilization.runtime.controlsd",
                   "--params", params_path or self.args.params, "--mode", self.args.mode,
                   "--hold-seconds", str(self.args.hold_seconds), "--port", str(self.args.port)] + self.extra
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
    root.title(f"Stabilization: {args.mode}")
    top = ttk.Frame(root, padding=8)
    top.grid(sticky="nsew")
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)

    state = tk.StringVar(value="starting")
    attitude = tk.StringVar(value="")
    ttk.Label(top, textvariable=state, font=("TkDefaultFont", 12, "bold")).grid(row=0, column=0, columnspan=6,
                                                                               sticky="w")
    ttk.Label(top, textvariable=attitude, font=("TkFixedFont", 11)).grid(row=1, column=0, columnspan=6, sticky="w")

    buttons = ttk.Frame(top)
    buttons.grid(row=2, column=0, columnspan=6, sticky="w", pady=6)

    table = ttk.LabelFrame(top, text="Thrusters: thrust factor (lower sends more PWM), force asked, percent sent",
                           padding=6)
    table.grid(row=3, column=0, columnspan=6, sticky="nsew")
    for column, title in enumerate(("Thruster", "Thrust factor", "", "Force", "Sent")):
        ttk.Label(table, text=title).grid(row=0, column=column, sticky="w", padx=4)
    scale_vars, scale_texts, force_vars, sent_vars = [], [], [], []

    def send_scale(index):
        value = round(scale_vars[index].get(), 2)
        scale_vars[index].set(value)
        scales[index] = value
        controller.send(f"scale {index + 1} {value}")

    for i, name in enumerate(THRUSTER_NAMES):
        var = tk.DoubleVar(value=scales[i])
        text = tk.StringVar(value=f"{scales[i]:.2f}")
        var.trace_add("write", lambda *_, v=var, t=text: t.set(f"{v.get():.2f}"))
        ttk.Label(table, text=name).grid(row=i + 1, column=0, sticky="w", padx=4)
        slider = ttk.Scale(table, from_=SCALE_RANGE[0], to=SCALE_RANGE[1], variable=var, length=260)
        slider.grid(row=i + 1, column=1, padx=4)
        slider.bind("<ButtonRelease-1>", lambda _e, i=i: send_scale(i))
        ttk.Label(table, textvariable=text, width=5).grid(row=i + 1, column=2, sticky="w")
        force, sent = tk.StringVar(value="-"), tk.StringVar(value="-")
        ttk.Label(table, textvariable=force, width=10, font=("TkFixedFont", 10)).grid(row=i + 1, column=3, sticky="w")
        ttk.Label(table, textvariable=sent, width=6, font=("TkFixedFont", 10)).grid(row=i + 1, column=4, sticky="w")
        scale_vars.append(var)
        scale_texts.append(text)
        force_vars.append(force)
        sent_vars.append(sent)

    logbox = tk.Text(top, height=10, width=100, state="disabled")
    logbox.grid(row=4, column=0, columnspan=6, sticky="nsew", pady=(8, 0))
    top.rowconfigure(4, weight=1)
    top.columnconfigure(5, weight=1)

    def log(text):
        logbox.configure(state="normal")
        logbox.insert("end", text + "\n")
        logbox.see("end")
        logbox.configure(state="disabled")

    def restart():
        if args.connect:
            log("Restart works only when this window started controlsd.")
            return
        log("Restarting controlsd with the current thrust factors ...")
        controller.stop()
        # Start from a copy of the parameters with the current factors, so
        # they apply from the first step without waiting for the command port.
        os.makedirs("logs", exist_ok=True)
        path = os.path.join("logs", "stab-gui-params.json")
        with open(args.params) as handle:
            data = json.load(handle)
        data["motor"]["water_scale"] = [round(v, 3) for v in scales]
        with open(path, "w") as handle:
            json.dump(data, handle, indent=2)
        controller.start(path)

    def save():
        paths = [args.params] + ([] if os.path.abspath(args.params) == os.path.abspath("motors.json")
                                 else ["motors.json"])
        written = save_scales(paths, scales)
        log(f"Saved thrust factors {scales} to {', '.join(written)} (backups *.before-scale-gui)")

    def quit_all():
        controller.stop()
        root.destroy()

    for column, (label, action) in enumerate((
            ("Arm", lambda: controller.send("arm")),
            ("Abort (thrusters off)", lambda: controller.send("abort")),
            ("Restart", restart),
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
            state.set(f"{status['mode']}{reason}")
            roll, pitch, yaw = status["rpy_deg"]
            attitude.set(f"roll {roll:+6.1f}   pitch {pitch:+6.1f}   heading {yaw:+7.1f} deg")
            forces = status.get("forces_N") or [None] * 6
            sent = [int(round(v)) for v in (status.get("thruster_sent_pct") or [0] * 6)]
            for i in range(6):
                force_vars[i].set("off" if forces[i] is None or forces[i] == 0 else f"{forces[i]:+.3f} N")
                sent_vars[i].set(f"{sent[i]:+d}%")
        root.after(100, refresh)

    root.protocol("WM_DELETE_WINDOW", quit_all)
    controller.start()
    if any(abs(v - 1.0) > 1e-9 for v in scales):
        log(f"Thrust factors from {args.params}: {scales}")
    refresh()
    try:
        root.mainloop()
    finally:
        controller.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="imu.json", help="parameters file (default imu.json)")
    parser.add_argument("--mode", default="tilt", choices=("tilt", "height", "hold", "bench"),
                        help="controlsd mode (default tilt)")
    parser.add_argument("--hold-seconds", type=float, default=3600.0,
                        help="how long HOLD lasts before DONE (default 3600)")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--connect", metavar="HOST",
                        help="attach to a controlsd already running on HOST instead of starting one")
    args, extra = parser.parse_known_args(argv)
    run_gui(args, extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
