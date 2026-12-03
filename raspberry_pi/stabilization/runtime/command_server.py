"""Arm, abort and status over Wi-Fi while the vehicle floats at the surface.

A plain TCP line protocol, so `nc <pi-address> 5005` works as a client:

    status            one JSON line with mode, attitude, position and faults
    arm [token]       start the run: 5 s delay, surface calibration, descent, hold
    abort [token]     stop thrusters now; the vehicle floats up
    stop [token]      abort, then exit the program

Underwater the link drops. Nothing in the control loop waits for it.
"""

import json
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
        if command not in ("arm", "abort", "stop"):
            return "error: commands are status, arm, abort, stop"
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
