import contextlib
import io
import json
import math
from types import SimpleNamespace
import unittest

import numpy as np

from raspberry_pi.stabilization import params as P
from raspberry_pi.stabilization.control import Stabilizer
from raspberry_pi.stabilization.hoop_mission import APPROACH, DONE, PASS, SCAN, HoopMission
from raspberry_pi.stabilization.mathutil import q_to_R
from raspberry_pi.stabilization.plant import Plant
from raspberry_pi.stabilization.runtime.controlsd import Runtime, build_mission
from raspberry_pi.stabilization.runtime.hal import MotorOutput
from raspberry_pi.stabilization.runtime.vision_link import frame_message
from raspberry_pi.stabilization.supervisor import ABORT, Health
from test.test_runtime import Pin, PlantClock, PlantImu, PlantLink


def hoop_frame(now, center=(0.0, 0.0, 0.4), axis=(0.0, 0.0, 1.0), state="confirmed", pose_time=None):
    pose = SimpleNamespace(center=center, axis=axis)
    hoop = SimpleNamespace(state=state, fit=SimpleNamespace(pose=pose, axis_valid=True))
    return json.loads(frame_message(now, (1280, 960), [], True, hoop, pose_time))


class HoopMissionTest(unittest.TestCase):
    def setUp(self):
        self.frames = []
        vision = SimpleNamespace(poll=lambda: self.frames)
        self.mission = HoopMission(Stabilizer(P.make_params()), vision)
        self.mission.navigation_started_at = 0.0
        self.mission._start_scan(0.0, 0.0, 1.0, 4.0, "test scan")

    def observe(self, now, **kwargs):
        self.frames[:] = [hoop_frame(now, **kwargs)]
        return self.mission.step(now, Health())

    def test_requires_fresh_axis_and_distinct_aligned_frames(self):
        self.observe(0.8, pose_time=0.0)
        self.assertEqual(self.mission.mode, SCAN)
        self.observe(1.0, state="candidate")
        self.assertEqual(self.mission.mode, SCAN)

        self.observe(1.2, axis=(0.3, 0, 0.95))
        self.assertEqual(self.mission.mode, APPROACH)
        self.assertEqual(self.mission.surge_sent, 0)
        self.assertGreater(self.mission.yaw_torque, 0)

        self.observe(1.4)
        self.observe(1.5, pose_time=1.4)
        self.assertEqual(self.mission.aligned, 1)
        self.observe(1.6)
        self.assertEqual(self.mission.mode, APPROACH)
        self.observe(1.8)
        self.assertEqual(self.mission.mode, PASS)
        self.assertGreater(self.mission.surge_sent, 0)

        self.frames.clear()
        self.mission.step(1.9, Health(link_ok=False))
        self.assertEqual(self.mission.mode, ABORT)
        self.assertEqual(self.mission.surge, 0)

    def test_simulated_pass_clears_the_far_rim_and_stops(self):
        wiring = {"pi_motor": [3, 5, 6, 1, 4, 2], "polarity": [1, -1, 1, -1, 1, -1], "map_verified": True}
        params = P.make_params({"motor": wiring, "hydro": {"net_buoyancy_N": 0.0}})
        plant = Plant(params, position=(-1.40, 0.41, -0.44), euler=(0, 0, math.radians(-5)))
        clock = PlantClock(plant)
        center = np.array([-0.65, 0.45, -0.46])
        camera_offset = np.array([0.2, 0.0, 0.0])
        next_frame = clock.now
        crossing_offsets = []

        def poll():
            nonlocal next_frame
            if clock.now < next_frame:
                return []
            next_frame += 0.1
            R = q_to_R(plant.q)
            forward, right, down = R.T @ (center - plant.p) - camera_offset
            ax, ay, az = R[0, :]
            if mission.mode == PASS and abs(center[0] - plant.p[0]) <= 0.055:
                crossing_offsets.append(np.linalg.norm((center - plant.p)[1:]))
            return [hoop_frame(clock.now, (right, down, forward), (ay, az, ax),
                               state="confirmed" if forward > 0.20 else "unknown")]

        mission = build_mission(params, SimpleNamespace(
            mode="hoop", no_sonar=False, hold_height=None, hold_seconds=90.0, start_delay=0.1,
            still_seconds=0.4, push_down=0.0, push_up=0.0, buoyancy=None, scan_lift=0.0, min_push=0.1,
            yaw_sign=1.0, hoop_pass_speed=0.1, vision_inbox=SimpleNamespace(poll=poll)))
        mission.bench_bias = plant.gyro_bias
        pins = [Pin() for _ in range(6)]
        output = MotorOutput(PlantLink(plant, params, pins, clock), pins, clock=clock)
        log = io.StringIO()
        runtime = Runtime(params, PlantImu(plant), output, mission, clock=clock, sleep=clock.sleep, log=log)
        runtime.handle_command("arm", clock.now)
        with contextlib.redirect_stdout(io.StringIO()):
            runtime.run(until=clock.now + 95.0)

        lines = [json.loads(line) for line in log.getvalue().splitlines()]
        phases = [line["hoop_phase"] for line in lines]
        self.assertIn(PASS, phases, mission.reason)
        self.assertEqual(mission.mode, DONE, mission.reason)
        self.assertTrue(crossing_offsets)
        self.assertLess(max(crossing_offsets), 0.0254)
        self.assertGreater(plant.p[0] + camera_offset[0] - 0.42, center[0] + 0.055)
        self.assertEqual(lines[-1]["thrusters_pct"], [0.0] * 6)
        self.assertTrue(all(sum(bool(pct) for pct in line["thrusters_pct"]) <= 3 for line in lines))

    def test_oblique_view_moves_onto_axis_before_turning(self):
        output = self.observe(1.0, axis=(0.64, 0.0, 0.77))
        self.assertEqual(self.mission.mode, APPROACH)
        self.assertEqual(self.mission.surge_sent, 0.0)
        self.assertEqual(self.mission.yaw_sent, 0.0)
        self.assertLess(output[5], 0.0)


if __name__ == "__main__":
    unittest.main()
