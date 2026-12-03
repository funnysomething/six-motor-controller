"""Host tests for the Pi runtime: ESP32 link, motor output safety, command server, full loop.

The full-loop test runs the real Runtime against the plant through fake IMU,
fake ESP32 and fake DIR pins, on a simulated clock, with scrambled wiring.
"""

import contextlib
import io
import json
import socket
import unittest

import numpy as np

from raspberry_pi.stabilization import params as P
from raspberry_pi.stabilization.calibration.dive import CalibrationDive
from raspberry_pi.stabilization.control import Stabilizer
from raspberry_pi.stabilization.plant import Plant
from raspberry_pi.stabilization.runtime.command_server import CommandServer
from raspberry_pi.stabilization.runtime.controlsd import Runtime
from raspberry_pi.stabilization.runtime.hal import Esp32Link, MotorOutput, checksum
from raspberry_pi.stabilization.supervisor import DONE, HOLD, RunPlan, Supervisor


class Message:
    class Msg(bytearray):
        pass

    @classmethod
    def write(cls, address, data):
        msg = cls.Msg(data)
        msg.is_read = False
        return msg

    @classmethod
    def read(cls, address, size):
        msg = cls.Msg()
        msg.is_read = True
        msg.size = size
        return msg


class FakeEsp32Bus:
    """Behaves like the classic ESP32 slave: each read returns the status prepared at the previous read."""

    def __init__(self, version=2, ack=True):
        self.version = version
        self.ack = ack
        self.applied = bytes(6)
        self.sequence = bytes(4)
        self.blocks = [(0, 0, 0, 255)] * 3  # state, sequence, mm, age
        self.prepared = bytes(32)

    def status(self):
        head = bytes((0x5A, self.version)) + self.sequence + bytes((0,)) + self.applied
        status = head + bytes((checksum(head),))
        if self.version == 2:
            for sensor, (state, seq, mm, age) in enumerate(self.blocks):
                block = bytes((0xD1 + sensor, (seq << 2) | state)) + mm.to_bytes(2, "little") + bytes((age,))
                status += block + bytes((checksum(block),))
        else:
            for sensor, (state, seq, mm, age) in enumerate(self.blocks):
                block = bytes((0xD1 + sensor, state)) + mm.to_bytes(2, "little")
                check = checksum(status + block) if sensor == 0 else checksum(block)
                status += block + bytes((check,))
        return status.ljust(32, b"\0")

    def i2c_rdwr(self, msg):
        if not msg.is_read:
            if self.ack:
                self.sequence, self.applied = bytes(msg[2:6]), bytes(msg[6:12])
            return
        msg.extend(self.prepared)
        self.prepared = self.status()


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Pin:
    def __init__(self):
        self.value = False

    def on(self):
        self.value = True

    def off(self):
        self.value = False


class LinkTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()

    def link(self, bus):
        return Esp32Link(bus, Message, channel_map=(3, 4, 5, 0, 1, 2), clock=self.clock, sleep=self.clock.sleep)

    def test_v2_reports_each_measurement_once_with_its_age(self):
        bus = FakeEsp32Bus()
        link = self.link(bus)
        bus.blocks = [(1, 5, 1234, 12), (2, 9, 0, 3), (0, 0, 0, 255)]
        samples = link.transact([10, 0, 0, 0, 0, 0])
        self.assertEqual(bus.applied, bytes((0, 0, 0, 10, 0, 0)))  # Pi motor 1 -> channel 4
        self.assertEqual([(s, r) for s, r, _ in samples], [(0, 1.234), (1, None)])
        self.assertAlmostEqual(samples[0][2], 0.122, places=3)  # block age plus the 2 ms since the reply was prepared
        self.assertEqual(link.transact([0] * 6), [])  # same sequences: nothing new
        bus.blocks[0] = (1, 6, 1240, 2)
        self.assertEqual([s for s, _, _ in link.transact([0] * 6)], [0])

    def test_v1_firmware_still_works(self):
        bus = FakeEsp32Bus(version=1)
        link = self.link(bus)
        bus.blocks = [(1, 0, 800, 0), (1, 0, 900, 0), (1, 0, 1000, 0)]
        self.assertEqual(len(link.transact([0] * 6)), 3)
        self.assertEqual(link.transact([0] * 6), [])
        self.clock.now += 0.31
        self.assertEqual(len(link.transact([0] * 6)), 3)
        self.assertEqual(link.version, 1)

    def test_poll_confirms_the_frame_the_stale_status_describes(self):
        bus = FakeEsp32Bus()
        link = self.link(bus)
        bus.blocks = [(1, 5, 1234, 12), (0, 0, 0, 255), (0, 0, 0, 255)]
        self.assertEqual(link.poll(), (None, []))  # nothing sent yet
        first = link.send([10, 0, 0, 0, 0, 0])
        self.assertEqual(bus.applied, bytes((0, 0, 0, 10, 0, 0)))
        # The first read returns the status prepared before anything was sent.
        token, _ = link.poll()
        self.assertIsNone(token)
        second = link.send([20, 0, 0, 0, 0, 0])
        token, samples = link.poll()  # prepared at the last read: confirms the first frame
        self.assertEqual(token, first)
        self.assertEqual([(s, r) for s, r, _ in samples], [(0, 1.234)])
        link.send([30, 0, 0, 0, 0, 0])
        self.assertEqual(link.poll()[0], second)
        self.assertEqual(link.misses_in_row, 0)

    def test_missing_ack_counts_misses(self):
        link = self.link(FakeEsp32Bus(ack=False))
        self.assertIsNone(link.transact([0] * 6))
        self.assertIsNone(link.transact([0] * 6))
        self.assertEqual(link.misses_in_row, 2)


class LaggedAcks:
    """Acknowledges, at each poll, the frame sent two sends earlier, as the real ESP32 does."""

    lag = 2

    def _init_acks(self):
        self.tokens = []
        self.ack = getattr(self, "ack", True)

    def _sent(self):
        self.tokens.append(len(self.tokens) + 1)
        return self.tokens[-1]

    def _acked_token(self):
        if not self.ack or len(self.tokens) < self.lag:
            self.misses_in_row += 1 if self.tokens else 0
            return None
        self.misses_in_row = 0
        return self.tokens[-self.lag]


class FakeLink(LaggedAcks):
    def __init__(self, clock, ack=True):
        self.clock = clock
        self.ack = ack
        self.frames = []
        self.misses_in_row = 0
        self.version = 2
        self._init_acks()

    def send(self, magnitudes):
        self.frames.append(list(magnitudes))
        return self._sent()

    def poll(self):
        return self._acked_token(), []

    def transact(self, magnitudes):
        self.frames.append(list(magnitudes))
        return [] if self.ack else None


class MotorOutputTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.pins = [Pin() for _ in range(6)]
        self.link = FakeLink(self.clock)
        self.out = MotorOutput(self.link, self.pins, pause_s=0.5, clock=self.clock)

    def step(self, percents):
        _, sent = self.out.apply(percents)
        self.clock.now += 0.02
        return sent

    def test_reversal_waits_for_acknowledged_zero_and_pause(self):
        self.assertEqual(self.step([40, 0, 0, 0, 0, 0])[0], 40)
        self.assertTrue(self.pins[0].value)
        zero_sent_at = self.clock.now  # the next frame carries 0 for motor 1
        flipped_at = None
        for _ in range(40):
            sent = self.step([-40, 0, 0, 0, 0, 0])
            if sent[0]:
                flipped_at = self.clock.now - 0.02
                break
            self.assertTrue(self.pins[0].value)  # DIR untouched while it may still spin
        self.assertEqual(sent[0], -40)
        self.assertFalse(self.pins[0].value)
        # The ESP32 confirms the zero two steps after it is sent, then the 0.5 s pause runs.
        self.assertGreaterEqual(flipped_at - zero_sent_at, 0.539)
        self.assertLess(flipped_at - zero_sent_at, 0.565)

    def test_unacknowledged_frame_counts_as_running(self):
        self.step([40, 0, 0, 0, 0, 0])
        self.link.ack = False
        for _ in range(100):
            sent = self.step([-40, 0, 0, 0, 0, 0])
        self.assertEqual(sent[0], 0)
        self.assertTrue(self.pins[0].value)

    def test_stop_waits_for_the_zero_to_be_confirmed(self):
        self.step([40, 0, 0, 0, 0, 0])
        self.assertIsNotNone(self.out.stop())
        self.assertEqual(self.link.frames[-1], [0] * 6)
        self.link.ack = False
        self.assertIsNone(self.out.stop())

    def test_dry_run_sends_zero(self):
        self.out.enabled = False
        _, sent = self.out.apply([40, -40, 30, 0, 0, 10])
        self.assertEqual(sent, [0] * 6)
        self.assertEqual(self.link.frames[-1], [0] * 6)

    def test_every_command_is_clamped_to_the_limit(self):
        _, sent = self.out.apply([90, -70, 50, -50, 20, 0])
        self.assertEqual(sent, [50, -50, 50, -50, 20, 0])
        self.assertEqual(self.link.frames[-1], [50, 50, 50, 50, 20, 0])


class CommandServerTest(unittest.TestCase):
    def test_arm_needs_token_and_abort_never_does(self):
        server = CommandServer(lambda: {"mode": "DISARMED"}, host="127.0.0.1", port=0, token="secret").start()
        try:
            with socket.create_connection(("127.0.0.1", server.port), timeout=2) as conn:
                reader = conn.makefile("r")
                for line, expect in (("status", '{"mode": "DISARMED"}'), ("arm", "error"),
                                     ("arm secret", "ok: arm"), ("abort", "ok: abort"), ("fly", "error")):
                    conn.sendall((line + "\n").encode())
                    self.assertTrue(reader.readline().startswith(expect), line)
            self.assertEqual(list(server.pending()), ["arm", "abort"])
        finally:
            server.close()


class PlantImu:
    def __init__(self, plant):
        self.plant = plant

    def read_motion(self):
        return self.plant.imu()

    def read_mag(self):
        return None

    def read_pressure_hPa(self):
        return 1013.0


class PlantLink(LaggedAcks):
    """ESP32 stand-in: PWM magnitudes plus DIR pins drive the plant through the real wiring."""

    def __init__(self, plant, params, pins, clock):
        self.plant, self.params, self.pins, self.clock = plant, params, pins, clock
        self.misses_in_row = 0
        self.version = 2
        self.next_sonar = clock() + 0.1
        self.sensor = 0
        self.pending = []
        self._init_acks()

    def send(self, magnitudes):
        signed = [m if pin.value else -m for m, pin in zip(magnitudes, self.pins)]
        thruster = [signed[p - 1] for p in self.params["motor"]["pi_motor"]]
        self.plant.set_percents(thruster)
        self.peak = max(getattr(self, "peak", 0), max(abs(v) for v in thruster))
        return self._sent()

    def poll(self):
        now = self.clock()
        while now >= self.next_sonar:
            # Report under the ESP32 sensor number the sonar is wired to.
            esp32 = self.params["sonar"]["esp32_sensor"][self.sensor] - 1
            self.pending.append((self.next_sonar, esp32, self.plant.sonar(self.sensor)))
            self.sensor = (self.sensor + 1) % 3
            self.next_sonar += 0.1
        ready = [p for p in self.pending if now >= p[0] + 0.06]
        self.pending = [p for p in self.pending if now < p[0] + 0.06]
        return self._acked_token(), [(sensor, value, now - at) for at, sensor, value in ready]

    def transact(self, magnitudes):
        self.send(magnitudes)
        return self.poll()[1]


class PlantClock(Clock):
    """Simulated time: sleeping steps the plant in fixed 5 ms steps.

    The plant keeps its own time, so a wait that is not a whole number of
    steps carries over and plant time never falls behind the clock.
    """

    def __init__(self, plant):
        super().__init__()
        self.plant = plant
        self.plant_time = self.now

    def sleep(self, seconds):
        self.now += seconds
        while self.plant_time + 0.005 <= self.now + 1e-9:
            self.plant.step(0.005)
            self.plant_time += 0.005


class FullLoopTest(unittest.TestCase):
    def test_runtime_arms_descends_holds_and_finishes(self):
        # Scrambled wiring, recorded in the parameters the way identify_motors would.
        params = P.make_params({"motor": {"pi_motor": [3, 5, 6, 1, 4, 2], "polarity": [1, -1, 1, -1, 1, -1],
                                          "map_verified": True},
                                "sonar": {"esp32_sensor": [2, 3, 1]}})
        plant = Plant(params, position=(-1.0, 0.45, -0.88))
        clock = PlantClock(plant)
        pins = [Pin() for _ in range(6)]
        link = PlantLink(plant, params, pins, clock)
        output = MotorOutput(link, pins, clock=clock)
        mission = Supervisor(Stabilizer(params), RunPlan(hold_height_m=0.40, hold_seconds=40))
        log = io.StringIO()
        runtime = Runtime(params, PlantImu(plant), output, mission, clock=clock, sleep=clock.sleep, log=log)
        commands = iter([["arm"]])
        runtime.run(commands=lambda: next(commands, []), until=clock.now + 45)
        self.assertEqual(mission.mode, HOLD)
        errors = []
        for _ in range(15):
            runtime.run(until=clock.now + 1.0)
            errors.append(plant.p - mission.stab.target.position)
        self.assertLess(np.abs(errors[-8:]).max(), 0.04)
        runtime.run(until=clock.now + 40)
        self.assertEqual(mission.mode, DONE)
        self.assertLess(plant.p[2], -0.75)  # floating back up
        status = runtime.status()
        self.assertEqual(status["overruns"], 0)
        record = json.loads(log.getvalue().splitlines()[-1])
        self.assertEqual(record["mode"], DONE)


def run_dive(net_buoyancy_N, r_cb_m):
    """The calibration dive through controlsd against a plant with these trim values."""
    wiring = {"pi_motor": [3, 5, 6, 1, 4, 2], "polarity": [1, -1, 1, -1, 1, -1], "map_verified": True}
    truth = P.make_params({"motor": wiring,
                           "hydro": {"net_buoyancy_N": net_buoyancy_N, "r_cb_m": r_cb_m,
                                     "m_eff": [4.5, 5.5, 6.0], "i_eff": [0.029, 0.070, 0.10]},
                           "sonar": {"valid_beam_deg": 10.0}})
    params = P.make_params({"motor": wiring, "sonar": {"esp32_sensor": [3, 1, 2]}})
    plant = Plant(truth, position=(-1.0, 0.45, -0.88))
    clock = PlantClock(plant)
    pins = [Pin() for _ in range(6)]
    output = MotorOutput(PlantLink(plant, params, pins, clock), pins, clock=clock)
    dive = CalibrationDive(Stabilizer(params))
    runtime = Runtime(params, PlantImu(plant), output, dive, clock=clock, sleep=clock.sleep)
    commands = iter([["arm"]])
    with contextlib.redirect_stdout(io.StringIO()):
        runtime.run(commands=lambda: next(commands, []), until=clock.now + 600)
    return dive, runtime, output


class DiveThroughRuntimeTest(unittest.TestCase):
    def test_calibration_dive_runs_and_recovers_the_plant(self):
        """The plant hangs tilted past the sonar beam at the surface.

        The dive must level the vehicle before it needs a down echo, hold trim
        through each phase, and still recover the plant's parameters.
        """
        dive, runtime, output = run_dive(0.4, [0.001, -0.00075, -0.020])
        self.assertEqual(dive.mode, DONE, dive.reason)
        self.assertEqual(runtime.overruns_total, 0)
        self.assertEqual(output.link.peak, 50)  # used, never exceeded
        result = dive.result
        hydro = result["params"]["hydro"]
        for got, want in zip(hydro["m_eff"], [4.5, 5.5, 6.0]):
            self.assertAlmostEqual(got, want, delta=0.1 * want)
        self.assertAlmostEqual(hydro["i_eff"][2], 0.10, delta=0.015)
        self.assertAlmostEqual(hydro["net_buoyancy_N"], 0.4, delta=0.05)
        self.assertTrue(np.allclose(hydro["r_cb_m"], [0.001, -0.00075, -0.020], atol=0.001))
        self.assertAlmostEqual(result["params"]["sonar"]["valid_beam_deg"], 10.0, delta=1.0)
        self.assertTrue(result["ballast_ok"])
        self.assertTrue(hydro["verified"] and result["params"]["motor"]["verified"])
        self.assertTrue(any("of a 50% limit" in line for line in result["report"]), result["report"])

    def test_untrimmed_vehicle_stops_and_names_the_motor_limit(self):
        """At 50% PWM a 4 mm buoyancy offset uses up a vertical thruster just to stay level."""
        dive, _, output = run_dive(0.6, [0.004, -0.003, -0.020])
        self.assertEqual(dive.mode, "ABORT")
        self.assertIn("50% motor limit", dive.reason)
        self.assertEqual(list(output.link.plant.command), [0] * 6)


if __name__ == "__main__":
    unittest.main()
