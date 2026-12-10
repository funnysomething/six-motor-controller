"""Arm, abort and status over Wi-Fi while the vehicle floats at the surface.

A plain TCP line protocol, so `nc <pi-address> 5005` works as a client:

    status            one JSON line with mode, attitude, position and faults
    arm [token]       start the run: 5 s delay, surface calibration, descent, hold
    abort [token]     stop thrusters now; the vehicle floats up
    stop [token]      abort, then exit the program
    set N P [token]   manual mode: thruster TN at P percent, positive is its
                      positive force (T3-T5 lift the vehicle)
    seconds S [token] manual mode: how long each arm runs, 0.5-600 s
    scale N V [token] set thruster TN's thrust factor (motor.water_scale) to V,
                      0.2-2.0, while it runs; lower V sends that thruster more PWM
    move D S P [token] remote mode: the same move a piezo packet gives,
                      direction D for S seconds at P percent; "move stop"
                      cancels the running move

Underwater the link drops. Nothing in the control loop waits for it.
"""

import json

from ..acoustic_remote import DIRECTION_CODES, MAX_SECONDS
import queue
import socketserver
import threading


class CommandServer:
    def __init__(self, status_fn, host="0.0.0.0", port=5005, token=None):
        self.commands = queue.Queue()
        self.status_fn = status_fn
        self.token = token
        server = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                for raw in self.rfile:
                    reply = server.handle_line(raw.decode("utf-8", "replace").strip())
                    self.wfile.write((reply + "\n").encode())

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self.server = Server((host, port), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def handle_line(self, line):
        words = line.split()
        if not words:
            return "error: empty command"
        command, args = words[0].lower(), words[1:]
        if command == "status":
            return json.dumps(self.status_fn())
        if command in ("set", "seconds"):
            try:
                if command == "set":
                    thruster, value = int(args[0]), float(args[1])
                    if not 1 <= thruster <= 6 or not -100 <= value <= 100:
                        return "error: set N P, thruster 1-6, percent -100 to 100"
                    line, rest = f"set {thruster} {value}", args[2:3]
                else:
                    value = float(args[0])
                    if not 0.5 <= value <= 600:
                        return "error: seconds 0.5-600"
                    line, rest = f"seconds {value}", args[1:2]
            except (IndexError, ValueError):
                return "error: set N P, or seconds S"
            if self.token is not None and rest != [self.token]:
                return "error: wrong or missing token"
            self.commands.put(line)
            return f"ok: {line}"
        if command == "move":
            usage = f"error: move D S P, D one of {', '.join(DIRECTION_CODES)}, S 0.1-{MAX_SECONDS:g} s, P 0-100"
            if args[:1] == ["stop"]:
                # Stopping never needs a token, as abort.
                self.commands.put("remote stop 0 0")
                return "ok: remote stop 0 0"
            try:
                direction, seconds, percent = args[0].lower(), float(args[1]), float(args[2])
            except (IndexError, ValueError):
                return usage
            if direction not in DIRECTION_CODES or not 0.1 <= seconds <= MAX_SECONDS or not 0 <= percent <= 100:
                return usage
            if self.token is not None and args[3:4] != [self.token]:
                return "error: wrong or missing token"
            line = f"remote {direction} {seconds:g} {percent:g}"
            self.commands.put(line)
            return f"ok: {line}"
        if command == "scale":
            if len(args) < 2:
                return "error: scale N V, for thruster TN (1-6) and factor V (0.2-2.0)"
            try:
                thruster, value = int(args[0]), float(args[1])
            except ValueError:
                return "error: scale N V needs a whole number and a number"
            if not 1 <= thruster <= 6 or not 0.2 <= value <= 2.0:
                return "error: thruster 1-6, factor 0.2-2.0"
            if self.token is not None and args[2:3] != [self.token]:
                return "error: wrong or missing token"
            self.commands.put(f"scale {thruster} {value}")
            return f"ok: scale T{thruster} {value}"
        if command not in ("arm", "abort", "stop"):
            return "error: commands are status, arm, abort, stop, scale, set, seconds, move"
        if self.token is not None and args[:1] != [self.token] and command == "arm":
            return "error: wrong or missing token"
        # Abort and stop never need a token: stopping must always work.
        self.commands.put(command)
        return f"ok: {command}"

    def pending(self):
        while True:
            try:
                yield self.commands.get_nowait()
            except queue.Empty:
                return
