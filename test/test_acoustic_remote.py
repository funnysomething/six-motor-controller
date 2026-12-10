"""Piezo move commands: the wire format, the Pi-side reader, and the remote mission."""

import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from raspberry_pi.stabilization import params as P
from raspberry_pi.stabilization.acoustic_remote import (
    AcousticRemote, Command, crc8, decode_payload, encode_packet, encode_payload)
from raspberry_pi.stabilization.control import Stabilizer
from raspberry_pi.stabilization.runtime.acoustic_link import Deduplicator, PiezoCommands
from raspberry_pi.stabilization.runtime.hal import PiezoTracker, checksum
from raspberry_pi.stabilization.runtime.command_server import CommandServer
from raspberry_pi.stabilization.supervisor import ABORT, Health


class ProtocolTest(unittest.TestCase):
    def test_crc8_matches_the_standard_check_value(self):
        # CRC-8 (poly 0x07, init 0, no reflection) of "123456789" is 0xF4.
        self.assertEqual(crc8(b"123456789"), 0xF4)

    def test_packet_layout(self):
        packet = encode_packet("forward", 3, 40, counter=1)
        self.assertEqual(packet[:2], bytes((0xAA, 0xD3)))
        self.assertEqual(packet[2:5], bytes((0x11, 30, 40)))
        self.assertEqual(packet[5], crc8(packet[2:5]))

    def test_round_trip_every_direction(self):
        for direction in ("forward", "back", "left", "right", "up", "down", "yaw_left", "yaw_right"):
            payload = encode_payload(direction, 2.5, 35, counter=9)
            self.assertEqual(decode_payload(payload), Command(direction, 2.5, 35.0, 9))

    def test_stop_needs_no_duration(self):
        self.assertEqual(decode_payload(encode_payload("stop", 0, 0)).direction, "stop")

    def test_rejects_bad_fields(self):
        self.assertIsNone(decode_payload(bytes((0x0F, 10, 20))))  # direction 15 is unused
        self.assertIsNone(decode_payload(bytes((0x01, 10, 101))))  # over 100 %
        self.assertIsNone(decode_payload(bytes((0x01, 0, 20))))  # forward for 0 s
        with self.assertRaises(ValueError):
            encode_payload("forward", 30, 20)
        with self.assertRaises(ValueError):
            encode_payload("sideways", 1, 20)



def status_with(count, payload, bad=0):
    """A 44-byte status reply carrying the piezo blocks the firmware appends."""
    block = bytes((0xE1, count)) + bytes(payload)
    diag = bytes((0xE2, bad, 120, 8, 22))
    return bytes(32) + block + bytes((checksum(block),)) + diag + bytes((checksum(diag),))


class TrackerTest(unittest.TestCase):
    def test_new_count_is_a_new_packet(self):
        tracker = PiezoTracker()
        tracker.update(status_with(5, (0x11, 30, 40)))
        self.assertEqual(tracker.take_new(), [])  # first reading: from before the run
        tracker.update(status_with(5, (0x11, 30, 40)))
        tracker.update(status_with(6, (0x28, 10, 25)))
        self.assertEqual(tracker.take_new(), [bytes((0x28, 10, 25))])
        self.assertEqual(tracker.fields()["piezo_peak"], [120, 8])

    def test_ignores_short_or_corrupt_status(self):
        tracker = PiezoTracker()
        tracker.update(bytes(32))  # firmware without the piezo blocks
        self.assertIsNone(tracker.count)
        bad = bytearray(status_with(1, (0x11, 30, 40)))
        bad[34] ^= 1
        tracker.update(bytes(bad))
        self.assertEqual((tracker.count, tracker.malformed), (None, 1))


class CommandsTest(unittest.TestCase):
    def make(self):
        now = [0.0]
        inbox = []

        def take():
            taken = list(inbox)
            inbox.clear()
            return taken

        return PiezoCommands(take, clock=lambda: now[0], echo=None), inbox, now

    def test_drops_repeats_of_one_command(self):
        commands, inbox, now = self.make()
        inbox.append(bytes((0x11, 30, 40)))
        self.assertEqual(commands.pending(), ["remote forward 3 40"])
        now[0] = 0.8
        inbox.append(bytes((0x11, 30, 40)))
        self.assertEqual(commands.pending(), [])
        now[0] = 1.6
        inbox.append(bytes((0x21, 30, 40)))  # next counter: a new command
        self.assertEqual(commands.pending(), ["remote forward 3 40"])
        inbox.append(bytes((0x0F, 30, 40)))  # unused direction code
        self.assertEqual(commands.pending(), [])
        self.assertEqual((commands.packets, commands.repeats, commands.invalid), (3, 1, 1))

    def test_same_counter_after_the_window_is_new(self):
        dedup = Deduplicator(window_s=5.0)
        command = Command("left", 1.0, 20.0, 3)
        self.assertTrue(dedup.accept(command, 0.0))
        self.assertFalse(dedup.accept(command, 4.0))
        self.assertTrue(dedup.accept(command, 9.5))


class FirmwareDecoderTest(unittest.TestCase):
    def test_decoder_finds_synthesized_packets(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("A host C++ compiler is required for the firmware decoder test")
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "piezo_fsk_test"
            subprocess.run([compiler, "-std=c++11", "-Wall", "-Wextra", "-Werror", "-I", str(project / "include"),
                            str(project / "test" / "piezo_fsk_test.cpp"), "-o", str(executable)],
                           check=True, capture_output=True, text=True)
            subprocess.run([str(executable)], check=True, capture_output=True, text=True)


class CommandServerTest(unittest.TestCase):
    def setUp(self):
        self.server = CommandServer(dict, port=0, token="t").start()

    def tearDown(self):
        self.server.close()

    def test_move(self):
        self.assertEqual(self.server.handle_line("move forward 3 40 t"), "ok: remote forward 3 40")
        self.assertTrue(self.server.handle_line("move forward 3 40").startswith("error"))
        self.assertTrue(self.server.handle_line("move forward 30 40 t").startswith("error"))
        self.assertEqual(self.server.handle_line("move stop"), "ok: remote stop 0 0")
        self.assertEqual(list(self.server.pending()), ["remote forward 3 40", "remote stop 0 0"])


def healthy():
    return Health(imu_age_s=0.0, link_ok=True, sonar_age_s=[math.inf] * 3, sonar_range_m=[None] * 3,
                  overruns_in_row=0, enclosure_pressure_rise_hPa=0.0)


class MissionTest(unittest.TestCase):
    def setUp(self):
        self.stab = Stabilizer(P.defaults())
        self.mission = AcousticRemote(self.stab, start_delay_s=1.0, still_s=0.5)
        self.now = 0.0
        self.mission.arm(self.now)

    def run_for(self, seconds):
        out = None
        for _ in range(round(seconds / 0.02)):
            self.now += 0.02
            self.stab.imu(self.now, np.zeros(3), np.array([0.0, 0.0, -1.0]))
            self.mission.record_imu(np.zeros(3), np.array([0.0, 0.0, -1.0]))
            out = self.mission.step(self.now, healthy())
        return out

    def thruster(self, percents, index):
        """Motor percent back in the positive-force convention."""
        m = self.stab.maps[index]
        return percents[index] * m.forward_sign * m.polarity

    def test_drops_commands_before_it_settles(self):
        note = self.mission.command("forward", 2, 30, self.now)
        self.assertIn("dropped", note)
        self.assertEqual(self.mission.dropped, 1)

    def test_forward_runs_for_its_time_then_stops(self):
        self.run_for(2.0)
        self.assertEqual(self.run_for(0.1), [0.0] * 6)
        self.mission.command("forward", 1.0, 30, self.now)
        out = self.run_for(0.5)
        self.assertAlmostEqual(self.thruster(out, 0), 30.0)
        self.assertAlmostEqual(self.thruster(out, 1), 30.0)
        self.assertEqual([out[i] for i in (2, 3, 4, 5)], [0.0] * 4)
        self.assertEqual(self.run_for(0.6), [0.0] * 6)
        self.assertNotEqual(self.mission.mode, ABORT)

    def test_strength_is_capped_by_the_motor_limit(self):
        self.run_for(2.0)
        self.mission.command("right", 1.0, 100, self.now)
        out = self.run_for(0.1)
        self.assertAlmostEqual(self.thruster(out, 5), self.stab.maps[5].max_percent)

    def test_yaw_and_left(self):
        self.run_for(2.0)
        self.mission.command("yaw_right", 1.0, 20, self.now)
        out = self.run_for(0.1)
        self.assertAlmostEqual(self.thruster(out, 0), -20.0)  # T1, starboard, back: nose right
        self.assertAlmostEqual(self.thruster(out, 1), 20.0)
        self.mission.yaw_sign = -1.0
        self.mission.command("yaw_right", 1.0, 20, self.now)
        out = self.run_for(0.1)
        self.assertAlmostEqual(self.thruster(out, 0), 20.0)
        self.assertAlmostEqual(self.thruster(out, 1), -20.0)
        self.mission.command("left", 1.0, 25, self.now)
        out = self.run_for(0.1)
        self.assertAlmostEqual(self.thruster(out, 5), -25.0)
        self.assertEqual(out[0], 0.0)

    def test_up_uses_the_vertical_thrusters_only(self):
        self.run_for(2.0)
        self.mission.command("up", 1.0, 50, self.now)
        out = self.run_for(0.3)
        self.assertEqual(self.mission.steps[0]["lift_N"], 0.7)
        lifts = [self.thruster(out, i) for i in (2, 3, 4)]
        self.assertTrue(all(v > 0 for v in lifts), lifts)
        self.assertEqual([out[i] for i in (0, 1, 5)], [0.0] * 3)

    def test_stop_cancels_a_move(self):
        self.run_for(2.0)
        self.mission.command("back", 5.0, 30, self.now)
        self.assertNotEqual(self.run_for(0.1), [0.0] * 6)
        self.mission.command("stop", 0, 0, self.now)
        self.assertEqual(self.run_for(0.1), [0.0] * 6)


if __name__ == "__main__":
    unittest.main()
