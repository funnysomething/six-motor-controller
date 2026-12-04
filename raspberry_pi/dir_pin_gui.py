"""GUI for setting each motor direction pin HIGH or LOW while I2C PWM stays at zero.

    python3 -m raspberry_pi.dir_pin_gui

Each of the six DIR pins has its own HIGH and LOW buttons. The ESP32 link keeps
receiving the same all-zero PWM frame on the normal heartbeat, so the I2C
traffic never changes and no motor can move while you flip pins. The window
shows the level set and the level measured on each pin (via pinctrl).

If the I2C link drops, the controller stops everything and drives every DIR
pin LOW; the table shows that. Close the motor GUI and dir_pin_test first:
only one program can own the pins and the ESP32 link.
"""

import sys

from . import motor_control as mc

POLL_MS = 200
LOCK_TIMEOUT = 0.1


class DirPins:
    """Drive DIR outputs directly, never touching the PWM frame the heartbeat sends."""

    def __init__(self, controller):
        self.controller = controller

    def set_pins(self, levels):
        """levels maps motor index (0-5) to True (HIGH) or False (LOW).

        Returns an error string, or "" on success."""
        controller = self.controller
        if not controller.lock.acquire(timeout=LOCK_TIMEOUT):
            return "Controller busy (I2C reconnecting); try again."
        try:
            if controller.fault is not None or controller.done.is_set():
                return f"Controller stopped: {controller.fault}"
            if any(controller.speeds):
                return "PWM is not zero; refusing to change DIR."
            for motor, high in levels.items():
                output = controller.outputs[motor]
                output.on() if high else output.off()
            controller._record_outputs()
            return ""
        finally:
            controller.lock.release()


class DirPinGui:
    def __init__(self, root, controller, pin_levels):
        import tkinter as tk
        from tkinter import ttk

        self.root = root
        self.controller = controller
        self.pins = DirPins(controller)
        self.pin_levels = pin_levels
        self.message = ""
        root.title("DIR pin test (PWM held at 0%)")
        root.protocol("WM_DELETE_WINDOW", root.quit)

        frame = ttk.Frame(root, padding=12)
        frame.grid(sticky="nsew")
        headers = ("Motor", "Pi GPIO", "Header pin", "", "", "Set", "Measured")
        for column, text in enumerate(headers):
            ttk.Label(frame, text=text, font=("TkDefaultFont", 10, "bold")).grid(
                row=0, column=column, padx=6, pady=(0, 6), sticky="w")

        self.set_labels, self.measured_labels, self.buttons = [], [], []
        for motor, pin in enumerate(mc.DIRECTION_PINS):
            row = motor + 1
            ttk.Label(frame, text=str(motor + 1)).grid(row=row, column=0, padx=6, sticky="w")
            ttk.Label(frame, text=str(pin)).grid(row=row, column=1, padx=6, sticky="w")
            ttk.Label(frame, text=str(mc.DIRECTION_HEADER_PINS[motor])).grid(row=row, column=2, padx=6, sticky="w")
            high = ttk.Button(frame, text="HIGH", width=6, command=lambda m=motor: self.set({m: True}))
            low = ttk.Button(frame, text="LOW", width=6, command=lambda m=motor: self.set({m: False}))
            high.grid(row=row, column=3, padx=2, pady=2)
            low.grid(row=row, column=4, padx=2, pady=2)
            set_label = tk.Label(frame, text="?", width=6, anchor="w")
            measured_label = tk.Label(frame, text="?", width=30, anchor="w")
            set_label.grid(row=row, column=5, padx=6, sticky="w")
            measured_label.grid(row=row, column=6, padx=6, sticky="w")
            self.buttons += [high, low]
            self.set_labels.append(set_label)
            self.measured_labels.append(measured_label)

        all_row = ttk.Frame(frame)
        all_row.grid(row=mc.MOTOR_COUNT + 1, column=0, columnspan=7, pady=(10, 4), sticky="w")
        for text, high in (("All HIGH", True), ("All LOW", False)):
            button = ttk.Button(all_row, text=text,
                                command=lambda h=high: self.set({m: h for m in range(mc.MOTOR_COUNT)}))
            button.pack(side="left", padx=(0, 6))
            self.buttons.append(button)
        ttk.Button(all_row, text="Quit", command=root.quit).pack(side="left", padx=(12, 0))

        self.status = ttk.Label(frame, text="", justify="left")
        self.status.grid(row=mc.MOTOR_COUNT + 2, column=0, columnspan=7, sticky="w")
        ttk.Label(frame, justify="left", foreground="gray30",
                  text="Measure each MDD10A DIR input against GND on the same header: "
                       "about 3.3 V HIGH, 0 V LOW.").grid(row=mc.MOTOR_COUNT + 3, column=0, columnspan=7, sticky="w")
        self.poll()

    def set(self, levels):
        self.message = self.pins.set_pins(levels)
        self.refresh()

    def poll(self):
        self.refresh()
        self.root.after(POLL_MS, self.poll)

    def refresh(self):
        controller = self.controller
        speeds, directions, read_error = controller.output_sample or ((0,) * mc.MOTOR_COUNT, None, "")
        levels, level_error = self.pin_levels.latest or (None, "reading...")
        for motor, pin in enumerate(mc.DIRECTION_PINS):
            set_high = None if directions is None else bool(directions[motor])
            self.set_labels[motor].config(
                text="?" if set_high is None else ("HIGH" if set_high else "LOW"),
                fg="black" if set_high is None else ("green4" if set_high else "blue3"))
            measured = None if levels is None else levels.get(pin)
            if measured is None:
                text, color = "?", "black"
            else:
                text, color = measured[1].upper(), "black"
                if set_high is not None and (measured[1] == "hi") != set_high:
                    text, color = f"{text}  differs from set", "red3"
            self.measured_labels[motor].config(text=text, fg=color)

        stopped = controller.fault is not None or controller.done.is_set()
        for button in self.buttons:
            button.state(["disabled"] if stopped else ["!disabled"])
        ack = controller.last_pwm_ack_at
        age = "none" if ack is None else f"{mc.time.monotonic() - ack:.1f} s ago"
        lines = [f"I2C: PWM frame {tuple(abs(v) for v in speeds)} sent every "
                 f"{mc.HEARTBEAT_INTERVAL:.1f} s; last ack {age}"]
        if stopped:
            lines.append(f"Controller stopped: {controller.fault}. Restart the program.")
        for note in (controller.link_notice, read_error and f"DIR readback error: {read_error}",
                     level_error and f"Measured levels: {level_error}", self.message):
            if note:
                lines.append(note)
        self.status.config(text="\n".join(lines))


def main(argv=None):
    try:
        import tkinter as tk
    except ImportError:
        print("Install GUI support: sudo apt install python3-tk", file=sys.stderr)
        return 1
    from gpiozero import DigitalOutputDevice
    from smbus2 import SMBus, i2c_msg

    pin_factory = mc.make_gpio_factory(None)
    try:
        with SMBus(1) as bus:
            controller = mc.MotorController(mc.I2CPwm(bus, i2c_msg, mc.I2C_ADDRESS, mc.DEFAULT_PWM_MAP),
                                            mc.make_output_factory(pin_factory, DigitalOutputDevice))
            pin_levels = mc.PinLevelMonitor()
            try:
                root = tk.Tk()
                try:
                    DirPinGui(root, controller, pin_levels)
                    root.mainloop()
                finally:
                    root.destroy()
            finally:
                pin_levels.close()
                controller.close()
    except KeyboardInterrupt:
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
