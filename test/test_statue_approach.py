"""controlsd --mode statue: find the statue with the camera, steer to it and touch it.

The closed-loop tests run the real controlsd Runtime, Stabilizer, allocator and output layer against the
plant simulator, with a pinhole camera that sees a statue standing on the tank floor.
"""

import argparse
import contextlib
import io
import json
import math
import os
import tempfile
import time
import unittest
from unittest.mock import Mock

import numpy as np

from raspberry_pi.stabilization import params as P
from raspberry_pi.stabilization.control import Stabilizer
from raspberry_pi.stabilization.mathutil import q_to_R
from raspberry_pi.stabilization.plant import Plant
from raspberry_pi.stabilization.runtime import controlsd
from raspberry_pi.stabilization.runtime.controlsd import Runtime
from raspberry_pi.stabilization.runtime.hal import MotorOutput
from raspberry_pi.stabilization.runtime.vision_link import Inbox, Sender, frame_message
from raspberry_pi.stabilization.statue_approach import (APPROACH, BACK_OFF, LOST, SCAN, SINK, TOUCH, ApproachPlan,
                                                        StatueApproach, pick_statue)
from raspberry_pi.stabilization.supervisor import ABORT, DONE, Health
from test.test_runtime import Pin, PlantClock, PlantImu, PlantLink

WIDTH, HEIGHT = 1280, 960


def message(t, *tracks, frame=(WIDTH, HEIGHT)):
    return dict(t=t, frame=list(frame), network=True,
                tracks=[dict(id=i, label=label, box=list(box), clipped=[]) for i, (label, box) in enumerate(tracks)])


class PickStatueTest(unittest.TestCase):
    def test_bearing_and_elevation_signs(self):
        s = pick_statue(message(1.0, ("undecided", (900, 600, 1000, 700))), 1283)
        self.assertGreater(s.bearing, 0)  # right of centre: starboard
        self.assertGreater(s.elevation, 0)  # below centre
        self.assertAlmostEqual(math.degrees(s.bearing), math.degrees(math.atan2(310, 1283)), places=6)
        self.assertAlmostEqual(s.fill, 100 / 960)

    def test_never_a_reflection_and_real_first(self):
        self.assertIsNone(pick_statue(message(1.0, ("reflection", (0, 0, 500, 500))), 1283))
        s = pick_statue(message(1.0, ("undecided", (0, 0, 400, 400)), ("real", (600, 400, 650, 450)),
                                ("reflection", (100, 100, 900, 900))), 1283)
        self.assertEqual(s.label, "real")
        s = pick_statue(message(1.0, ("undecided", (0, 0, 40, 40)), ("undecided", (600, 400, 800, 600))), 1283)
        self.assertEqual(s.track_id, 1)  # the largest when nothing is decided

    def test_any_statue_ignores_reflections_and_keeps_the_first(self):
        only = message(1.0, ("reflection", (0, 0, 500, 500)))
        self.assertIsNone(pick_statue(only, 1283))
        self.assertEqual(pick_statue(only, 1283, any_statue=True).label, "reflection")
        both = message(1.0, ("undecided", (0, 0, 100, 100)), ("real", (600, 400, 900, 700)))
        self.assertEqual(pick_statue(both, 1283, any_statue=True).track_id, 1)  # largest first
        self.assertEqual(pick_statue(both, 1283, any_statue=True, keep_id=0).track_id, 0)  # then keeps it
        self.assertEqual(pick_statue(both, 1283, any_statue=True, keep_id=7).track_id, 1)  # gone: largest

    def test_focal_scales_with_frame_width(self):
        a = pick_statue(message(1.0, ("undecided", (900, 400, 1000, 500))), 1283)
        b = pick_statue(message(1.0, ("undecided", (450, 200, 500, 250)), frame=(640, 480)), 1283)
        self.assertAlmostEqual(a.bearing, b.bearing)


class VisionLinkTest(unittest.TestCase):
    def test_messages_arrive_and_a_missing_listener_is_harmless(self):
        path = os.path.join(tempfile.mkdtemp(), "v.sock")
        sender = Sender(path)
        sender.send(b"{}")  # nobody bound yet
        self.assertEqual(sender.dropped, 1)
        inbox = Inbox(path)
        try:
            self.assertEqual(inbox.poll(), [])

            class Track:
                id, label = 4, "real"

            class Blob:
                box, clipped = (1.0, 2.0, 3.0, 4.0), frozenset({"left"})

            sender.send(frame_message(12.5, (1280, 960), [(Blob(), Track())], True))
            sender.send(b"not json")
            got = inbox.poll()
            self.assertEqual(len(got), 1)
            self.assertEqual(got[0]["tracks"][0], dict(id=4, label="real", box=[1.0, 2.0, 3.0, 4.0], clipped=["left"]))
            self.assertEqual(inbox.bad, 1)
        finally:
            inbox.close()
            sender.close()
        self.assertFalse(os.path.exists(path))


class TouchAlignmentTest(unittest.TestCase):
    def setUp(self):
        self.vision = Mock()
        self.mission = StatueApproach(Stabilizer(P.make_params()), self.vision)
        self.mission.mode = APPROACH
        self.mission.navigation_started_at = 0.0

    def observe(self, now, box=None, clipped=(), health=None):
        frame = message(now) if box is None else message(now, ("real", box))
        if frame["tracks"]:
            frame["tracks"][0]["clipped"] = clipped
        self.vision.poll.return_value = [frame]
        self.mission.step(now, health or Health())

    def test_close_statue_waits_for_height_alignment(self):
        high = (440, 3, 840, 771)  # fills 80%, just over 4 deg above centre
        self.observe(0.0, high)
        self.assertEqual(self.mission.mode, APPROACH)
        self.assertAlmostEqual(self.mission.heave_sent, -0.75 * 0.55)
        self.assertEqual(self.mission.surge_sent, 0.0)

        self.observe(2.6, high)
        self.observe(2.7, high)
        self.assertEqual(self.mission.mode, APPROACH)
        self.assertEqual(self.mission.heave_sent, 0.0)
        self.assertEqual(self.mission.surge_sent, 0.0)

        self.observe(2.8, (440, 96, 840, 864))
        self.assertEqual(self.mission.mode, TOUCH)
        self.assertEqual(self.mission.surge_sent, self.mission.plan.touch_N)

    def test_clipped_statue_needs_a_visible_vertical_centre(self):
        self.observe(0.0, (440, 0, 840, 960), clipped=("top", "bottom"))
        self.assertEqual(self.mission.mode, APPROACH)
        self.assertEqual(self.mission.heave_sent, 0.0)
        self.assertEqual(self.mission.surge_sent, -self.mission.plan.back_N)

        self.observe(0.1, (440, 40, 840, 960), clipped=("bottom",))
        self.assertEqual(self.mission.mode, APPROACH)
        self.assertGreater(self.mission.heave_sent, 0.0)
        self.assertEqual(self.mission.surge_sent, 0.0)

    def test_touch_requires_a_detection_in_the_latest_frame(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.observe(0.0, (440, 96, 840, 864), health=Health(imu_age_s=1.0))
            self.assertEqual(self.mission.mode, APPROACH)
            self.observe(0.1)
        self.assertEqual(self.mission.mode, APPROACH)
        self.assertEqual(self.mission.surge_sent, 0.0)


class StatueCamera:
    """Pinhole camera on the plant, looking along body X; delivers frames late, like the real one."""

    def __init__(self, plant, clock, statue, size=(0.18, 0.25), focal=1283.0, fps=15.0, latency_s=0.12,
                 offset=(0.2, 0.0, 0.0), stop_at=None, start_at=0.0, resume_at=None):
        self.plant, self.clock = plant, clock
        self.statue = None if statue is None else np.asarray(statue, float)
        self.size, self.focal, self.period, self.latency = size, focal, 1.0 / fps, latency_s
        self.offset = np.asarray(offset, float)
        self.next_frame = clock.now + start_at  # the network loading after boot
        self.queue = []
        self.stop_at = None if stop_at is None else clock.now + stop_at  # seconds after the start
        self.resume_at = math.inf if resume_at is None else clock.now + resume_at
        self.closest_m = math.inf

    def camera_position(self):
        return self.plant.p + q_to_R(self.plant.q) @ self.offset

    def frame(self, t):
        tracks = []
        if self.statue is not None:
            camera = self.camera_position()
            self.closest_m = min(self.closest_m, float(np.linalg.norm((self.statue - camera)[:2])) - self.size[0] / 2)
            d = q_to_R(self.plant.q).T @ (self.statue - camera)
            if d[0] > 0.05:
                u, v = WIDTH / 2 + self.focal * d[1] / d[0], HEIGHT / 2 + self.focal * d[2] / d[0]
                hw, hh = self.focal * self.size[0] / 2 / d[0], self.focal * self.size[1] / 2 / d[0]
                box = [u - hw, v - hh, u + hw, v + hh]
                if box[2] > 0 and box[0] < WIDTH and box[3] > 0 and box[1] < HEIGHT:
                    clipped = [side for side, out in (("left", box[0] < 0), ("top", box[1] < 0),
                                                      ("right", box[2] > WIDTH), ("bottom", box[3] > HEIGHT)) if out]
                    box = [max(box[0], 0), max(box[1], 0), min(box[2], WIDTH), min(box[3], HEIGHT)]
                    tracks.append(dict(id=1, label="undecided", box=box, clipped=clipped))
        return dict(t=t, frame=[WIDTH, HEIGHT], network=True, tracks=tracks)

    def poll(self):
        now = self.clock.now
        while self.next_frame <= now:
            if self.stop_at is None or self.next_frame < self.stop_at or self.next_frame >= self.resume_at:
                self.queue.append((self.next_frame + self.latency, self.frame(self.next_frame)))
            self.next_frame += self.period
        ready = [m for at, m in self.queue if at <= now]
        self.queue = [(at, m) for at, m in self.queue if at > now]
        return ready


# Like the tank on 2026-12-07 and 12-08: light, barely damped yaw, a noisy gyro and a steady drift.
SINKS_N = -0.02
TANK = dict(plant_hydro=dict(i_eff=[0.029, 0.070, 0.04], ang_drag_lin=[0.08, 0.12, 0.02],
                                  ang_drag_quad=[0.10, 0.18, 0.02]), gyro_noise=0.01, yaw_drift_Nm=0.002)


def run_approach(start=(-1.6, 0.45, -0.45), yaw_deg=0.0, statue=(-0.45, 0.30, -0.125), seconds=500,
                 hold_seconds=300.0, plant_hydro=None, gyro_noise=0.002, yaw_drift_Nm=0.0, bench=True,
                 scan_lift=ApproachPlan.scan_lift_N, any_statue=False, plant_motor=None,
                 min_push=ApproachPlan.min_push_N, motor_start_pct=0.0, yaw_sign=1.0, swap_t1_t2=False,
                 phase_file=None, **camera):
    """The mission through controlsd's Runtime and the plant. Returns (mission, camera, plant, log lines)."""
    wiring = {"pi_motor": [3, 5, 6, 1, 4, 2], "polarity": [1, -1, 1, -1, 1, -1], "map_verified": True}
    params = P.make_params({"motor": wiring, "hydro": {"net_buoyancy_N": 0.0}})
    # The vehicle sinks slowly (2026-12-08), which the sweep's lift is set against.
    truth = P.make_params({"motor": dict(wiring, **(plant_motor or {})),
                           "hydro": dict({"net_buoyancy_N": SINKS_N}, **(plant_hydro or {}))})
    plant = Plant(truth, position=start, euler=(0.0, 0.0, math.radians(yaw_deg)))
    clock = PlantClock(plant)
    cam = StatueCamera(plant, clock, statue, **camera)
    args = argparse.Namespace(mode="statue", no_sonar=False, attitude_bandwidth=None, hold_height=None,
                              hold_seconds=hold_seconds, start_delay=1.0, push_down=0.0, push_up=0.0, still_seconds=2.0,
                              buoyancy=None, camera_focal=ApproachPlan.focal_px, vision_inbox=cam,
                              scan_lift=scan_lift, any_statue=any_statue, min_push=min_push, yaw_sign=yaw_sign)
    mission = controlsd.build_mission(params, args)
    if bench:  # controlsd reads the bias on the bench while the camera loads
        mission.bench_bias = plant.gyro_bias.copy()
    pins = [Pin() for _ in range(6)]
    link = PlantLink(plant, params, pins, clock)
    output = MotorOutput(link, pins, clock=clock)
    log = io.StringIO()
    imu = PlantImu(plant)
    imu.read_motion = lambda: plant.imu(gyro_noise=gyro_noise)
    plant.external_torque_b = np.array([0.0, 0.0, yaw_drift_Nm])  # a steady push that turns it, like the tank
    runtime = Runtime(params, imu, output, mission, clock=clock, sleep=clock.sleep, log=log, phase_file=phase_file)
    runtime.handle_command("arm", clock.now)
    active = []
    original = plant.set_percents

    def watch(percents):
        active.append(sum(1 for p in percents if p))
        # A motor that does not start below motor_start_pct PWM, and gives its usual thrust above it.
        percents = [0.0 if abs(p) < motor_start_pct else p for p in percents]
        if swap_t1_t2:  # T1 and T2 on each other's outputs (opposite polarity): turning reversed, forward kept
            percents = [-percents[1], -percents[0]] + list(percents[2:])
        original(percents)

    plant.set_percents = watch
    with contextlib.redirect_stdout(io.StringIO()):
        runtime.run(until=clock.now + seconds)
    lines = [json.loads(line) for line in log.getvalue().splitlines()]
    return mission, cam, plant, lines, max(active), runtime


class ClosedLoopTest(unittest.TestCase):
    def phases(self, lines):
        seen = []
        for line in lines:
            if not seen or seen[-1] != line["statue_phase"]:
                seen.append(line["statue_phase"])
        return seen

    def test_statue_ahead_is_touched(self):
        mission, cam, plant, lines, most, runtime = run_approach()
        self.assertEqual(mission.mode, DONE, mission.reason)
        self.assertTrue(mission.touched, mission.reason)
        self.assertLess(cam.closest_m, 0.08)  # the nose reached the statue
        phases = self.phases(lines)
        self.assertLess(phases.index(APPROACH), phases.index(TOUCH))
        self.assertLess(phases.index(TOUCH), phases.index(BACK_OFF))
        self.assertLessEqual(most, 3)  # the current limit holds the whole run
        self.assertEqual(lines[-1]["thrusters_pct"], [0.0] * 6)
        self.assertEqual(runtime.status()["overruns"], 0)

    def test_close_statue_is_height_aligned_before_touch(self):
        mission, _, _, lines, _, _ = run_approach(start=(-1.055, 0.30, -0.093), hold_seconds=22, seconds=32)
        self.assertTrue(mission.touched, mission.reason)
        touch_index = next(i for i, line in enumerate(lines) if line["statue_phase"] == TOUCH)
        approach = [line for line in lines[:touch_index] if line["statue_phase"] == APPROACH]
        self.assertTrue(any(line["heave_sent_N"] < 0.0 for line in approach))
        self.assertTrue(all(line["surge_sent_N"] == 0.0 for line in approach))
        sighting = lines[touch_index]["statue_seen"]
        self.assertLess(abs(sighting["elevation_deg"]), mission.plan.heave_stop_deg)
        self.assertFalse(sighting["clipped"])

    def test_statue_behind_is_found_by_scanning(self):
        # Over the 200 s default on this slow-turning plant: a statue behind needs --hold-seconds.
        mission, cam, _, lines, most, _ = run_approach(yaw_deg=180.0, hold_seconds=400, seconds=500)
        self.assertTrue(mission.touched, mission.reason)
        phases = self.phases(lines)
        self.assertLess(phases.index(SCAN), phases.index(APPROACH))
        self.assertLess(cam.closest_m, 0.08)
        self.assertLessEqual(most, 3)

    def test_sweep_lifts_in_bursts_on_the_verticals_alone(self):
        mission, _, plant, lines, most, _ = run_approach(statue=None, hold_seconds=150, seconds=170, **TANK)
        lifting = [line for line in lines if line["statue_phase"] == SCAN and line["heave_N"] < 0]
        self.assertTrue(lifting)
        self.assertTrue(all(line["thrusters_pct"][0] == line["thrusters_pct"][1] == 0 for line in lifting))
        self.assertGreater(-plant.p[2], 0.2)  # sinking 0.02 N, it is still well off the floor
        _, _, plant, _, _, _ = run_approach(statue=None, hold_seconds=150, seconds=170, scan_lift=0.0, **TANK)
        self.assertLess(-plant.p[2], 0.1)  # without the lift it sinks to the floor
        self.assertLessEqual(most, 3)

    def test_motors_that_start_late_still_sweep_both_ways_and_lift(self):
        # In the tank it only drifted right and sank: the turns and the lift asked for 18-24% PWM, and
        # the motors were only ever seen to move it at about 29%. Pulses at that level move it.
        mission, _, plant, lines, most, _ = run_approach(statue=None, hold_seconds=150, seconds=170,
                                                         motor_start_pct=26, **TANK)
        offsets = [line["scan_offset_deg"] for line in lines if line["statue_phase"] == SCAN]
        self.assertGreater(max(offsets), 40)
        self.assertLess(min(offsets), -40)
        self.assertGreater(-plant.p[2], 0.3)  # held up against the slow sink
        _, _, plant, lines, _, _ = run_approach(statue=None, hold_seconds=150, seconds=170, motor_start_pct=26,
                                                min_push=0.0, **TANK)
        offsets = [line["scan_offset_deg"] for line in lines if line["statue_phase"] == SCAN]
        self.assertGreater(min(offsets), -10)  # without pulses: no turn to port
        self.assertLess(-plant.p[2], 0.1)  # and no lift
        self.assertLessEqual(most, 3)

    def test_t1_and_t2_wired_the_other_way_round_is_caught(self):
        # 2026-12-08 16:06: a push to starboard turned it to port, so braking spun it up to 44 deg/s.
        mission, _, _, lines, most, _ = run_approach(yaw_deg=30.0, swap_t1_t2=True, **TANK)
        self.assertTrue(mission.touched, mission.reason)
        self.assertEqual(lines[-1]["yaw_sign_flips"], 1)
        self.assertEqual(lines[-1]["yaw_sign"], -1)
        moving = [abs(line["yaw_rate_dps"]) for line in lines if line["statue_phase"] in (SCAN, APPROACH, LOST)]
        self.assertLess(max(moving), 25)
        mission, _, _, lines, _, _ = run_approach(yaw_deg=30.0, swap_t1_t2=True, yaw_sign=-1.0, **TANK)
        self.assertTrue(mission.touched, mission.reason)
        self.assertEqual(lines[-1]["yaw_sign_flips"], 0)  # told at the start: nothing to catch
        _, _, _, lines, _, _ = run_approach(yaw_deg=30.0, **TANK)
        self.assertEqual(lines[-1]["yaw_sign_flips"], 0)  # wired right: never flips
        self.assertLessEqual(most, 3)

    def test_phase_written_for_the_video(self):
        path = os.path.join(tempfile.mkdtemp(), "phase.txt")
        seen = set()
        import raspberry_pi.stabilization.runtime.vision_link as link
        original = link.write_phase

        def record(p, text):
            seen.add(text)
            original(p, text)

        link.write_phase = record
        try:
            run_approach(yaw_deg=60.0, phase_file=path, **TANK)
        finally:
            link.write_phase = original
        self.assertIn("SCAN look", seen)
        self.assertTrue(any(t.startswith("SCAN sweep right to 45") for t in seen), seen)
        self.assertTrue(any(t.startswith("APPROACH") for t in seen), seen)
        self.assertIn("DONE", seen)

    def test_pulses_average_to_the_push_asked_for(self):
        from raspberry_pi.stabilization.statue_approach import Pulser
        pulse = Pulser(0.2, 0.15)
        sent = [pulse(i * 0.02, 0.05) for i in range(500)]
        self.assertEqual(set(sent), {0.0, 0.2})
        self.assertAlmostEqual(sum(sent) * 0.02 / 10.0, 0.05, delta=0.005)
        self.assertEqual(Pulser(0.2, 0.15)(0.0, -0.3), -0.3)  # a big push passes through

    def test_looks_ahead_first_then_sweeps_both_ways(self):
        mission, _, _, lines, _, _ = run_approach(statue=None, hold_seconds=150, seconds=250, **TANK)
        scan = [line for line in lines if line["statue_phase"] == SCAN]
        self.assertEqual(scan[0]["scan_stage"], "look")
        self.assertTrue(all(line["surge_N"] == 0 for line in scan))
        offsets = [line["scan_offset_deg"] for line in scan]
        self.assertGreater(max(offsets), 43)  # to starboard first
        self.assertLess(min(offsets), -43)  # then to port
        self.assertGreater(max(offsets), 118)  # then wider
        first_port = next(i for i, o in enumerate(offsets) if o < -10)
        self.assertGreater(max(offsets[:first_port]), 43)
        self.assertLess(max(offsets[:first_port]), 55)

    def test_slow_turns_on_a_light_barely_damped_vehicle(self):
        # Like the vehicle on 2026-12-07: half the yaw inertia and almost no yaw drag, so it coasts.
        mission, cam, _, lines, most, _ = run_approach(yaw_deg=60.0, **TANK)
        self.assertTrue(mission.touched, mission.reason)
        moving = [line for line in lines if line["statue_phase"] in (SCAN, APPROACH, TOUCH, BACK_OFF)]
        self.assertLess(max(abs(line["yaw_rate_dps"]) for line in moving), 12.0)  # 30-77 deg/s in the tank
        for before, after in zip(moving, moving[1:]):
            if before["yaw_rate_dps"] * after["yaw_rate_dps"] < 0:  # never reverses while turning
                self.assertLess(abs(before["yaw_rate_dps"]), 2.0)
        self.assertLessEqual(most, 3)

    def test_turning_the_other_way_brakes_first(self):
        from raspberry_pi.stabilization.control import Stabilizer
        mission = StatueApproach(Stabilizer(P.make_params()), None)
        mission.rate = math.radians(10)
        torque = mission._yaw_torque(0.0, math.radians(-4))
        self.assertTrue(mission.braking)
        self.assertEqual(mission.rate_ref, 0.0)
        self.assertLess(torque, 0)  # opposes the turn
        self.assertGreaterEqual(torque, -mission.plan.brake_torque_Nm)
        mission.rate = math.radians(0.2)
        for i in range(1, 40):  # stopped for stopped_hold_s, then the new turn may start
            torque = mission._yaw_torque(i * 0.02, math.radians(-4))
        self.assertFalse(mission.braking)
        self.assertLess(mission.rate_ref, 0)

    def test_drift_while_settling_does_not_stop_the_scan(self):
        # On 2026-12-08 it turned a little and then sat still: the bias taken in the water held the drift,
        # so the gyro read a turn the vehicle was not making. The bias now comes from the bench.
        mission, _, _, lines, _, _ = run_approach(yaw_deg=-70.0, **TANK)
        self.assertTrue(mission.touched, mission.reason)
        self.assertEqual(lines[-1]["gyro_bias_source"], "bench")
        mission, _, _, lines, _, _ = run_approach(yaw_deg=-70.0, bench=False, hold_seconds=30, seconds=60, **TANK)
        self.assertEqual(lines[-1]["gyro_bias_source"], "water")

    def test_bench_gyro_takes_the_latest_still_window(self):
        from raspberry_pi.stabilization.statue_approach import BenchGyro
        rng = np.random.default_rng(1)
        clock = [0.0]
        samples = []

        def read_motion():
            clock[0] += 0.01
            handled = clock[0] < 2.0
            gyro = np.array([0.01, -0.02, 0.03]) + rng.normal(0, 0.1 if handled else 0.002, 3)
            samples.append(handled)
            return gyro, [0, 0, 1]

        bench = BenchGyro(read_motion, lambda g: -np.asarray(g), lambda: clock[0], sleep=lambda s: None)
        bench.sample_for(2.5)
        self.assertIsNone(bench.bias())  # handled, then too short still
        bench.sample_for(4.0)
        np.testing.assert_allclose(bench.bias(), [-0.01, 0.02, -0.03], atol=0.001)  # through the correction

    def test_camera_focal_off_by_a_third_still_touches(self):
        # The focal length in water is an estimate: steering must not depend on it being right.
        mission, cam, _, _, _, _ = run_approach(yaw_deg=40.0, focal=965.0)
        self.assertTrue(mission.touched, mission.reason)
        self.assertLess(cam.closest_m, 0.08)

    def test_no_statue_keeps_sweeping_until_the_time_limit(self):
        mission, _, plant, lines, most, _ = run_approach(statue=None, hold_seconds=600, seconds=700)
        self.assertEqual(mission.mode, DONE)
        self.assertIn("time limit 600 s", mission.reason)
        self.assertGreaterEqual(mission.sweeps_done, 1)
        self.assertIn(SINK, self.phases(lines))
        after = [line["scan_offset_deg"] for line in lines if line["sweeps_done"] == 1 and line["statue_phase"] == SCAN]
        self.assertGreater(max(after), 30)  # the next set sweeps back across the front, not on round the back
        self.assertEqual(lines[-1]["thrusters_pct"], [0.0] * 6)
        self.assertLessEqual(most, 3)

    def test_camera_gap_pauses_and_the_run_carries_on(self):
        mission, _, _, lines, _, _ = run_approach(yaw_deg=60.0, stop_at=12.0, resume_at=30.0)
        self.assertTrue(mission.touched, mission.reason)
        paused = [line for line in lines if line["paused"] == "no camera frames"]
        self.assertTrue(paused)
        self.assertTrue(all(line["statue_phase"] in (SCAN, APPROACH, LOST) for line in paused))
        self.assertTrue(all(line["surge_N"] == 0 for line in paused))
        mission, _, _, lines, _, _ = run_approach(yaw_deg=60.0, stop_at=12.0, hold_seconds=40, seconds=80)
        self.assertEqual(mission.mode, DONE)  # never ABORT: the time limit ends it
        self.assertIn("time limit", mission.reason)

    def test_countdown_waits_for_the_camera_and_the_limit_is_navigation_time(self):
        mission, _, _, lines, _, _ = run_approach(statue=None, start_at=40.0, hold_seconds=20.0, seconds=120)
        start = lines[0]["t"]
        first = {}
        for line in lines:
            first.setdefault(line["statue_phase"], line["t"])
        self.assertGreaterEqual(first["START_DELAY"] - start, 40.0)  # not before the first camera frame
        self.assertTrue(all(line["thrusters_pct"] == [0.0] * 6 for line in lines if line["t"] < first[SCAN]))
        self.assertIn("time limit 20 s", mission.reason)
        counting = [line["countdown_s"] for line in lines if line["countdown_s"] is not None]
        self.assertEqual(sorted(set(counting), reverse=True), [3, 2, 1])  # 1 s delay + 2 s still; navigation at 0
        self.assertFalse(any(line["camera_recording"] for line in lines if line["t"] < first["START_DELAY"]))
        self.assertAlmostEqual(first[DONE] - first[SCAN], 20.0, delta=0.1)

    def test_waits_for_the_camera_as_long_as_it_takes(self):
        plan = ApproachPlan(start_delay_s=0.0, still_s=0.1)
        params = P.make_params()
        from raspberry_pi.stabilization.control import Stabilizer
        from raspberry_pi.stabilization.supervisor import Health

        class Silent:
            def poll(self):
                return []

        mission = StatueApproach(Stabilizer(params), Silent(), plan)
        mission.arm(0.0)
        for i in range(20000):
            out = mission.step(i * 0.02, Health())
            self.assertEqual(out, [0.0] * 6)
        self.assertEqual(mission.mode, "WAIT_VISION")


class FollowTest(unittest.TestCase):
    def test_shows_lines_until_the_camera_records(self):
        out = os.path.join(tempfile.mkdtemp(), "run.out")
        script = ["[ 1.00] WAIT_VISION: waiting for the camera to start recording; keep the vehicle out of the water\n",
                  "camera recording | put it in the water | navigation starts in 15 s\n",
                  "[ 2.00] START_DELAY: camera recording: put the vehicle in the water now; navigation st",
                  "arts in 15 s\n", "camera recording | put it in the water | navigation starts in 14 s\n"]

        class Process:
            returncode = None

            def poll(self):
                if script:
                    with open(out, "a") as handle:
                        handle.write(script.pop(0))
                return None

        shown = []
        controlsd.follow(out, Process(), poll_s=0, write=shown.append)
        self.assertIn("[ 2.00] START_DELAY: camera recording: put the vehicle in the water now; navigation starts in 15 s",
                      shown)
        self.assertNotIn("camera recording | put it in the water | navigation starts in 14 s", shown)
        self.assertIn("CAMERA RECORDING: put the vehicle in the water now", shown[-1])

    def test_stops_when_the_run_ends(self):
        out = os.path.join(tempfile.mkdtemp(), "run.out")
        with open(out, "w") as handle:
            handle.write("controlsd error: no I2C bus")

        class Ended:
            returncode = 1

            def poll(self):
                return 1

        shown = []
        controlsd.follow(out, Ended(), poll_s=0, write=shown.append)
        self.assertEqual(shown[-2:], ["controlsd error: no I2C bus", "controlsd ended with code 1."])


class ControlsdArgumentsTest(unittest.TestCase):
    def test_statue_mode_needs_the_camera(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            controlsd.main(["--params", "x.json", "--mode", "statue", "--no-vision"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            controlsd.main(["--params", "x.json", "--mode", "hold", "--buoyancy", "0.2"])


if __name__ == "__main__":
    unittest.main()
