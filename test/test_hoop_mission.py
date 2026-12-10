"""controlsd --mode hoop: find the hoop, line up with its axis and pass through it.

The closed-loop tests run the real controlsd Runtime, Stabilizer, allocator and output layer against the plant
simulator. Their camera renders the hoop on the tank floor as the network would mask it and runs the real
hoop_target extractor on those masks, so the parallax sign is tested end to end.
"""

import argparse
import contextlib
import io
import json
import math
from types import SimpleNamespace
import unittest

import numpy as np

from raspberry_pi.stabilization import params as P
from raspberry_pi.stabilization.control import Stabilizer
from raspberry_pi.stabilization.hoop_mission import (BACK_UP, BLIND, COMMIT, DESCEND, POINT, HoopMission,
                                                     HoopPlan, parse_target)
from raspberry_pi.stabilization.mathutil import q_from_euler, q_to_R
from raspberry_pi.stabilization.plant import Plant
from raspberry_pi.stabilization.runtime import controlsd
from raspberry_pi.stabilization.runtime.controlsd import Runtime
from raspberry_pi.stabilization.runtime.hal import MotorOutput
from raspberry_pi.stabilization.statue_approach import SCAN
from raspberry_pi.stabilization.supervisor import DONE, Health
from raspberry_pi.underwater_vision.hoop_target import extract
from test.hoop_scene import RADIUS, render
from test.test_runtime import Pin, PlantClock, PlantImu, PlantLink

WIDTH, HEIGHT = 1280, 960
FOCAL = HoopPlan.focal_px


def target_message(t, center=(640, 480), size=0.5, parallax=(0.0, 0.0), clipped=(), source="opening"):
    half = size * WIDTH / 2
    return dict(t=t, frame=[WIDTH, HEIGHT], network=True, tracks=[], hoop_target=dict(
        center_px=list(center), source=source, size=size, outer_px=[center[0], center[1], half, half],
        opening_px=None, parallax=None if parallax is None else list(parallax), clipped=list(clipped), score=.6))


def empty_message(t):
    return dict(t=t, frame=[WIDTH, HEIGHT], network=True, tracks=[], hoop_target=None)


class ParseTargetTest(unittest.TestCase):
    def test_signs_and_range(self):
        s = parse_target(target_message(1.0, center=(740, 430), size=0.5), FOCAL)
        self.assertGreater(s.bearing, 0)  # right of centre: starboard
        self.assertLess(s.elevation, 0)  # above centre
        self.assertAlmostEqual(s.bearing, math.atan2(100, FOCAL))
        # half-height 320 px: range = R * f / 320
        self.assertAlmostEqual(s.range_m, RADIUS * FOCAL / 320, places=6)

    def test_nothing_or_garbage_is_none(self):
        self.assertIsNone(parse_target(empty_message(1.0), FOCAL))
        bad = target_message(1.0)
        bad["hoop_target"]["center_px"] = ["x", 3]
        self.assertIsNone(parse_target(bad, FOCAL))
        bad = target_message(1.0)
        bad["hoop_target"]["size"] = float("nan")
        self.assertIsNone(parse_target(bad, FOCAL))


class StepTest(unittest.TestCase):
    """The mission stepped by hand, with hand-made target messages."""

    def setUp(self):
        self.frames = []
        self.mission = HoopMission(Stabilizer(P.make_params()), SimpleNamespace(poll=lambda: self.frames))
        self.mission.navigation_started_at = 0.0
        self.mission.launch_yaw = self.mission.axis_yaw = 0.0
        self.mission._start_scan(0.0, 0.0, 1.0, 4.0, "test scan")

    def feed(self, now, message, health=None):
        self.frames[:] = [message]
        with contextlib.redirect_stdout(io.StringIO()):
            return self.mission.step(now, health or Health())

    def test_two_of_four_frames_start_pointing(self):
        self.feed(0.1, target_message(0.1, center=(900, 480)))
        self.assertEqual(self.mission.mode, SCAN)
        self.feed(0.2, empty_message(0.2))
        self.feed(0.3, target_message(0.3, center=(900, 480)))
        self.assertEqual(self.mission.mode, POINT)
        self.feed(0.32, target_message(0.32, center=(900, 480)))
        self.assertGreater(self.mission.yaw_torque, 0)  # turns to starboard, toward the hoop

    def test_old_runner_without_targets_is_ignored(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.frames[:] = [dict(t=0.1, frame=[WIDTH, HEIGHT], network=True, tracks=[])]
            self.mission.step(0.1, Health())
        self.assertIn("no hoop_target", out.getvalue())
        self.assertEqual(len(self.mission.seen), 0)

    def test_parallax_moves_the_axis_heading(self):
        # The camera 5 cm to starboard of an axis at 0 deg, 0.6 m away, pointing at the hoop centre.
        x, d = 0.05, 0.6
        los = -math.asin(x / d)
        half = math.degrees(math.atan2(RADIUS, d))
        self.mission.mode = POINT
        self.mission.stab.attitude.q = q_from_euler(0.0, 0.0, los)
        for i in range(8):
            t = 0.1 * (i + 1)
            message = target_message(t, size=2 * FOCAL * math.tan(math.radians(half)) / WIDTH, parallax=(x / RADIUS, 0))
            message["hoop_target"]["outer_px"][3] = FOCAL * RADIUS / d
            self.feed(t, message)
        self.assertEqual(self.mission.axis_samples and len(self.mission.axis_samples) >= 5, True)
        self.assertAlmostEqual(self.mission.axis_yaw, 0.0, delta=math.radians(0.5))
        self.assertAlmostEqual(self.mission.lateral_m(), x, delta=0.005)

    def test_consistent_parallax_can_correct_a_large_launch_heading_error(self):
        m = self.mission
        m.mode = POINT
        m.launch_yaw = m.axis_yaw = math.radians(75)
        self.feed(0.1, target_message(0.1, parallax=None))
        self.assertIsNone(m.y)
        self.assertEqual(m.sway_sent, 0.0)
        for i in range(2, 2 + m.plan.axis_min_samples):
            self.feed(i / 10, target_message(i / 10))
        self.assertAlmostEqual(m.axis_yaw, 0.0)
        self.assertAlmostEqual(m.y, 0.0)

    def test_clipped_opening_breaks_the_confirmation_and_stops_the_sway(self):
        m = self.mission
        m.mode, m.mode_since = POINT, 0.0
        for t in (0.1, 0.2):
            self.feed(t, target_message(t))
        self.assertEqual(m.settled, 2)
        self.feed(0.3, target_message(0.3, center=(640, 680), size=0.6, clipped=("bottom",)))
        self.assertEqual(m.settled, 0)
        self.assertGreaterEqual(m.z, m.plan.clipped_offset_m * m.plan.offset_alpha)  # clipped at the bottom: below
        self.assertEqual((m.heave_sent, m.sway_sent), (0.0, 0.0))
        self.assertLessEqual(m.surge_sent, 0.0)  # at most backing off to the stand-off
        self.feed(0.4, target_message(0.4))
        self.assertEqual(m.mode, POINT)

    def test_sway_toward_the_axis_line_runs_with_the_turn(self):
        m = self.mission
        m.mode, m.mode_since = POINT, 0.0
        m.axis_yaw = math.radians(10)  # the axis is 10 deg to starboard of the line of sight
        m.stab.attitude.q = q_from_euler(0.0, 0.0, 0.0)
        sways, t6, turned = [], [], []
        for i in range(30):
            t = round(0.1 + 0.02 * i, 2)
            output = self.feed(t, target_message(t, size=0.5, parallax=None))  # the axis stays where set
            sways.append(m.sway_sent)
            t6.append(output[5])
            turned.append(m.yaw_sent)
        # The axis line reaches back from the hoop to port of the vehicle, so the vehicle sits to starboard of it
        self.assertAlmostEqual(m.lateral_m(), m.sighting.range_m * math.sin(math.radians(10)))
        self.assertGreater(m.y, 0)
        self.assertTrue(any(sways) and all(v <= 0 for v in sways))  # and sways to port, gently
        self.assertTrue(all(abs(v) <= max(m.plan.point_sway_N, m.plan.min_push_N) + 1e-9 for v in sways))
        self.assertTrue(any(t6))  # T6 runs
        self.assertEqual(m.mode, POINT)  # 0.12 m off the axis line: not lined up

    def test_lined_up_frames_commit_then_blind_on_a_full_frame(self):
        m = self.mission
        m.mode, m.mode_since = POINT, 0.0
        for i in range(3):
            self.feed(0.1 * (i + 1), target_message(0.1 * (i + 1), size=0.5))
        self.assertEqual(m.mode, COMMIT)
        self.feed(0.4, target_message(0.4, size=0.6))
        self.assertGreater(m.surge_sent, 0)
        for t, size in ((0.5, 0.7), (0.6, 0.8), (0.7, 0.95)):  # growing as it closes in, not jumping
            self.feed(t, target_message(t, size=size))
        self.assertEqual(m.mode, BLIND)
        until = m.blind_until
        self.feed(0.6, empty_message(0.6), Health())
        self.assertEqual(m.mode, BLIND)  # a lost hoop does not stop the blind pass
        self.feed(until + 0.01, empty_message(until))
        self.assertEqual(m.mode, DONE)

    def test_point_waits_for_the_axis_line_then_loosens(self):
        m = self.mission
        m.mode, m.mode_since = POINT, 0.0
        m.axis_yaw = math.radians(1.2)  # about 14 mm off the axis line at 0.68 m: over y_ready_m, under twice it
        for i in range(5):
            self.feed(0.1 * (i + 1), target_message(0.1 * (i + 1), size=0.45))
        self.assertEqual(m.mode, POINT)
        t0 = m.plan.point_patience_s + 0.1
        for i in range(4):
            self.feed(t0 + 0.1 * i, target_message(t0 + 0.1 * i, size=0.45))
        self.assertEqual(m.mode, COMMIT)

    def test_no_commit_ends_lined_up(self):
        m = self.mission
        m.plan.no_commit = True
        m.mode, m.mode_since = POINT, 0.0
        for i in range(3):
            self.feed(0.1 * (i + 1), target_message(0.1 * (i + 1), size=0.5))
        self.assertEqual(m.mode, DONE)
        self.assertTrue(m.lined_up)

    def test_lost_close_backs_out_and_lost_far_holds(self):
        m = self.mission
        m.mode, m.mode_since = POINT, 0.0
        above = (640, 480 - FOCAL * math.tan(math.radians(10)))  # well above level: not safe to go through
        self.feed(0.1, target_message(0.1, center=above, size=0.65))
        self.feed(2.0, empty_message(2.0))
        self.assertEqual(m.mode, "BACK_OUT")
        self.assertLess(m.surge_sent, 0)
        m.mode, m.mode_since = POINT, 2.0
        self.feed(2.1, target_message(2.1, size=0.2))
        self.feed(4.0, empty_message(4.0))
        self.assertEqual(m.mode, "LOST")


    def test_pitch_is_taken_out_of_the_elevation(self):
        # Nose up 6 deg with the opening on the image centre: the opening is 6 deg above level, not level
        m = self.mission
        m.mode = POINT
        m.stab.attitude.q = q_from_euler(0.0, math.radians(6), 0.0)
        self.feed(0.1, target_message(0.1))
        self.assertAlmostEqual(math.degrees(m.sighting.elevation), -6.0, places=3)
        self.assertAlmostEqual(m.sighting.image_elevation, 0.0)
        self.assertLess(m.z, 0)  # the opening is above: heave up
        m.plan.level_sightings = False
        self.feed(0.2, target_message(0.2))
        self.assertAlmostEqual(m.sighting.elevation, 0.0)

    def test_height_with_the_hoop_in_view_is_gentle_both_ways_and_learns(self):
        m = self.mission
        plan = m.plan
        m.mode, m.mode_since = POINT, 0.0
        above = (640, 480 - FOCAL * math.tan(math.radians(8)))  # the opening above: it is too low
        below = (640, 480 + FOCAL * math.tan(math.radians(8)))  # the opening below: it is too high
        self.feed(0.1, target_message(0.1, center=above, size=0.45))
        up = m._height_push(0.12)
        self.assertLess(up, 0)
        self.assertGreaterEqual(up, -plan.height_up_N + m.height_i - 1e-9)
        m.offset_t = None
        self.feed(0.2, target_message(0.2, center=below, size=0.45))
        down = m._height_push(0.22)
        self.assertGreater(down, 0)  # down, gently
        self.assertLessEqual(down, plan.height_down_N + m.height_i + 1e-9)  # the gentle correction plus what it learned
        self.assertIsNone(m.heaving_since)  # no heave bursts: the turn keeps running
        for i in range(40):  # held too high: the integral learns to push down more
            t = 0.3 + 0.1 * i
            self.feed(t, target_message(round(t, 2), center=below, size=0.45))
        self.assertGreater(m.height_i, 0.005)

    def test_commit_and_blind_never_heave_up(self):
        m = self.mission
        m.mode, m.mode_since = COMMIT, 0.0
        above = (640, 480 - FOCAL * math.tan(math.radians(5)))  # closing in, the opening drifts above centre
        pushes = []
        for i in range(30):
            t = round(0.1 + 0.02 * i, 2)
            self.feed(t, target_message(t, center=above, size=0.6))
            pushes.append(m.heave_sent)
        self.assertTrue(all(p >= 0 for p in pushes))
        self.assertEqual(m.height_i, 0.0)  # nothing learned while going through
        m.height_i = 0.05  # a floating vehicle: the learned hold pushes down, and that is kept
        self.assertAlmostEqual(m._height_push(1.0), 0.05)
        m.height_i = -0.05  # a sinking one: no lift
        m.mode = BLIND
        self.assertEqual(m._height_push(1.1), 0.0)

    def test_backing_off_against_a_wall_stops_and_keeps_the_distance(self):
        m = self.mission
        m.mode, m.mode_since = POINT, 0.0
        for i in range(80):  # 0.67 of the frame, clipped at the top, and it does not shrink: a wall behind
            t = round(0.1 + 0.1 * i, 2)
            self.feed(t, target_message(t, center=(640, 300), size=0.67, clipped=("top",), parallax=None))
        self.assertGreaterEqual(m.surge_sent, 0.0)  # no longer reversing
        self.assertIsNotNone(m.standoff_high)
        self.assertEqual(m.mode, POINT)
        self.assertLess(m.z, 0)  # clipped at the top: the opening is above, so it rises
        self.assertLess(m._height_push(8.2), 0)
        m.sighting = None
        self.feed(9.0, empty_message(9.0))
        self.feed(11.0, empty_message(11.0))
        self.assertNotEqual(m.mode, "BACK_OUT")  # not back into the same wall

    def test_a_jumping_sighting_is_ignored_until_it_repeats(self):
        m = self.mission
        m.mode, m.mode_since = POINT, 0.0
        for t in (0.1, 0.2, 0.3):
            self.feed(t, target_message(t, size=0.5))
        goal = m.goal_yaw
        self.feed(0.4, target_message(0.4, center=(1100, 480), size=1.4))  # a patch of wall as the opening
        self.assertEqual(m.goal_yaw, goal)
        self.assertEqual(m.sighting.fill, 0.5)
        self.feed(0.5, target_message(0.5, size=0.52))  # the hoop again
        self.assertAlmostEqual(m.sighting.fill, 0.52)
        for t in (0.6, 0.7, 0.8):  # it really did move: three agreeing frames are taken
            self.feed(t, target_message(t, center=(1100, 480), size=1.0))
        self.assertAlmostEqual(m.sighting.fill, 1.0)
        self.assertGreater(m.goal_yaw, goal)

    def test_a_crescent_gives_the_side_of_the_axis_not_the_distance(self):
        m = self.mission
        m.mode = POINT
        for i in range(1, 1 + m.plan.axis_min_samples):
            message = target_message(i / 10, parallax=(-1.4, 0.0))
            message["hoop_target"]["ring_coverage"] = 0.4
            self.feed(i / 10, message)
        capped = m.axis_yaw
        self.assertLess(capped, 0)  # port of the axis line: the axis lies to port of the line of sight
        ratio = m.plan.axis_max_parallax * math.tan(m.sighting.angular_radius)
        self.assertAlmostEqual(capped, -math.asin(ratio), places=4)
        m.axis_samples.clear()
        for i in range(10, 10 + m.plan.axis_min_samples):
            message = target_message(i / 10, parallax=(-0.95, 0.0))
            message["hoop_target"]["ring_coverage"] = 1.0  # a full ring: the size is trusted
            self.feed(i / 10, message)
        self.assertAlmostEqual(m.axis_yaw, -math.asin(0.95 * math.tan(m.sighting.angular_radius)), places=4)

    def test_band_frames_hold_the_heading_then_back_out(self):
        m = self.mission
        m.mode, m.mode_since = POINT, 0.0
        self.feed(0.1, target_message(0.1, size=0.45))
        goal = m.goal_yaw
        self.feed(0.5, target_message(0.5, center=(900, 480), size=0.45, parallax=None, source="band"))
        self.assertEqual(m.goal_yaw, goal)  # a crescent's centre does not move the heading goal
        self.assertEqual(m.mode, POINT)
        self.feed(2.2, target_message(2.2, center=(900, 480), size=0.45, parallax=None, source="band"))
        self.assertEqual(m.mode, "BACK_OUT")
        self.assertLess(m.surge_sent, 0)
        self.feed(2.4, target_message(2.4, center=(900, 480), size=0.45, parallax=None, source="band"))
        self.assertEqual(m.mode, "BACK_OUT")  # only a whole opening ends the back-out
        self.feed(2.6, target_message(2.6, size=0.45))
        self.assertEqual(m.mode, POINT)

    def test_yaw_sign_is_never_flipped_in_hoop_mode(self):
        self.assertEqual(HoopMission.sign_check_phases, ())

    def test_close_and_centred_commits_from_point(self):
        m = self.mission
        m.mode, m.mode_since = POINT, 0.0
        for i in range(m.plan.settle_frames):
            self.feed(0.1 * (i + 1), target_message(0.1 * (i + 1), size=0.75, clipped=("bottom",)))
        self.assertEqual(m.mode, COMMIT)

    def test_lost_close_and_level_goes_blind(self):
        m = self.mission
        m.mode, m.mode_since = POINT, 0.0
        self.feed(0.1, target_message(0.1, center=(700, 480), size=0.65))
        self.feed(2.0, empty_message(2.0))
        self.assertEqual(m.mode, BLIND)

    def test_commit_close_with_only_band_goes_blind(self):
        m = self.mission
        m.mode, m.mode_since = COMMIT, 0.0
        self.feed(0.1, target_message(0.1, size=0.5))
        self.feed(2.5, target_message(2.5, size=0.6, parallax=None, source="band"))
        self.assertEqual(m.mode, BLIND)

    def test_close_but_off_the_axis_line_does_not_commit(self):
        m = self.mission
        m.mode, m.mode_since = POINT, 0.0
        m.axis_yaw = math.radians(6)  # about 0.05 m off the axis line at 0.5 m
        for t, size, clipped in ((0.1, 0.6, ()), (0.2, 0.6, ()), (0.3, 0.7, ("bottom",)), (0.4, 0.75, ("bottom",)),
                                 (0.5, 0.75, ("bottom",)), (0.6, 0.75, ("bottom",))):
            self.feed(t, target_message(t, size=size, clipped=clipped, parallax=None))
        self.assertGreater(m.y, m.plan.commit_close_y_m)
        self.assertEqual(m.mode, POINT)

class HoopCamera:
    """The vehicle's camera on the plant: renders the hoop, extracts its target, delivers frames late."""

    def __init__(self, plant, clock, hoop, axis=(1.0, 0.0, 0.0), focal=FOCAL, fps=10.0, latency_s=0.15,
                 offset=(0.2, 0.0, 0.0), jitter_px=0.0, parallax_sigma=0.0, drop=0.0, seed=1):
        self.plant, self.clock = plant, clock
        self.hoop = None if hoop is None else np.asarray(hoop, float)
        self.axis = np.asarray(axis, float)
        self.focal, self.period, self.latency = focal, 1.0 / fps, latency_s
        self.offset = np.asarray(offset, float)
        self.next_frame = clock.now
        self.queue = []
        # Mask noise: the network's masks come from 160x120 prototypes, 8 px per cell at 1280 wide, and the
        # hoop is missed on some frames.
        self.jitter_px, self.parallax_sigma, self.drop = jitter_px, parallax_sigma, drop
        self.rng = np.random.default_rng(seed)

    def noisy(self, target):
        if target is None or self.rng.random() < self.drop:
            return None
        n = lambda sigma: float(self.rng.normal(0.0, sigma)) if sigma else 0.0
        target["center_px"] = [v + n(self.jitter_px) for v in target["center_px"]]
        target["outer_px"] = [v + n(self.jitter_px) for v in target["outer_px"]]
        target["size"] = 2 * max(target["outer_px"][2:]) / WIDTH
        if target["parallax"] is not None:
            target["parallax"] = [v + n(self.parallax_sigma) for v in target["parallax"]]
        return target

    def frame(self, t):
        target = None
        if self.hoop is not None:
            R = q_to_R(self.plant.q)
            camera = self.plant.p + R @ self.offset
            found = render(camera, R, self.hoop, self.axis, self.focal)
            hit = extract(found, (WIDTH, HEIGHT))
            target = self.noisy(None if hit is None else hit.to_dict())
        return dict(t=t, frame=[WIDTH, HEIGHT], network=True, tracks=[], hoop_target=target)

    def poll(self):
        now = self.clock.now
        while self.next_frame <= now:
            self.queue.append((self.next_frame + self.latency, self.frame(self.next_frame)))
            self.next_frame += self.period
        ready = [m for at, m in self.queue if at <= now]
        self.queue = [(at, m) for at, m in self.queue if at > now]
        return ready


HOOP = (-0.55, 0.45, -RADIUS)  # standing on the floor (z = 0), axis along the tank


def run_hoop(start=(-1.45, 0.42, -0.40), yaw_deg=8.0, hoop=HOOP, seconds=260, hold_seconds=230.0, camera=None,
             plant_hydro=None, gyro_noise=0.002, yaw_drift_Nm=0.0, sonar=None, **plan):
    """The mission through controlsd's Runtime and the plant. Returns (mission, plant, log lines, most thrusters,
    radial offsets of the vehicle axis from the hoop axis while its centre was inside the band)."""
    wiring = {"pi_motor": [3, 5, 6, 1, 4, 2], "polarity": [1, -1, 1, -1, 1, -1], "map_verified": True}
    params = P.make_params({"motor": wiring, "hydro": {"net_buoyancy_N": 0.0}})
    truth = P.make_params({"motor": wiring, "hydro": dict({"net_buoyancy_N": 0.0}, **(plant_hydro or {}))})
    plant = Plant(truth, position=start, euler=(0.0, 0.0, math.radians(yaw_deg)))
    clock = PlantClock(plant)
    camera = HoopCamera(plant, clock, hoop, **(camera or {}))
    # The tank's sonars answer rarely. sonar=dict(valid=share of pings with a true echo, junk=share with a
    # random range); the rest report no echo. None: no echo ever, as if there were no sonar.
    sonar = dict(dict(valid=0.0, junk=0.0, seed=3), **(sonar or {}))
    rng = np.random.default_rng(sonar["seed"])
    true_sonar = plant.sonar

    def unreliable(sensor):
        draw = rng.random()
        if draw < sonar["valid"]:
            return true_sonar(sensor)
        if draw < sonar["valid"] + sonar["junk"]:
            return float(rng.uniform(0.02, 3.0))
        return None

    plant.sonar = unreliable
    crossing = []

    def poll():
        if hoop is not None and abs(plant.p[0] - hoop[0]) <= 0.055:
            crossing.append(float(np.hypot(plant.p[1] - hoop[1], plant.p[2] - hoop[2])))
        return camera.poll()

    args = argparse.Namespace(mode="hoop", no_sonar=False, attitude_bandwidth=None, hold_height=None,
                              hold_seconds=hold_seconds, start_delay=1.0, push_down=0.0, push_up=0.0,
                              still_seconds=2.0, buoyancy=None, camera_focal=FOCAL, scan_lift=None,
                              min_push=HoopPlan.min_push_N, yaw_sign=1.0, hoop_pass_speed=HoopPlan.pass_speed_m_s,
                              vision_inbox=SimpleNamespace(poll=poll))
    mission = controlsd.build_mission(params, args)
    for key, value in plan.items():
        setattr(mission.plan, key, value)
    mission.bench_bias = plant.gyro_bias.copy()
    pins = [Pin() for _ in range(6)]
    output = MotorOutput(PlantLink(plant, params, pins, clock), pins, clock=clock)
    log = io.StringIO()
    imu = PlantImu(plant)
    imu.read_motion = lambda: plant.imu(gyro_noise=gyro_noise)
    plant.external_torque_b = np.array([0.0, 0.0, yaw_drift_Nm])  # a steady push that turns it, like the tank
    runtime = Runtime(params, imu, output, mission, clock=clock, sleep=clock.sleep, log=log)
    runtime.handle_command("arm", clock.now)
    active = []
    original = plant.set_percents

    def watch(percents):
        active.append(sum(1 for p in percents if p))
        original(percents)

    plant.set_percents = watch
    with contextlib.redirect_stdout(io.StringIO()):
        runtime.run(until=clock.now + seconds)
    lines = [json.loads(line) for line in log.getvalue().splitlines()]
    return mission, plant, lines, max(active), crossing


def phases(lines):
    seen = []
    for line in lines:
        if not seen or seen[-1] != line["hoop_phase"]:
            seen.append(line["hoop_phase"])
    return seen


class ClosedLoopTest(unittest.TestCase):
    def test_passes_through_from_a_rough_start(self):
        mission, plant, lines, most, crossing = run_hoop()
        order = phases(lines)
        self.assertEqual(mission.mode, DONE, f"{mission.reason} | {order}")
        for earlier, later in ((DESCEND, POINT), (POINT, COMMIT), (COMMIT, BLIND)):
            self.assertLess(order.index(earlier), order.index(later), order)
        self.assertTrue(crossing, "never reached the hoop")
        self.assertLess(max(crossing), 0.0128, f"radial offset in the band up to {max(crossing) * 1000:.1f} mm")
        self.assertGreater(plant.p[0], HOOP[0] + 0.055 + 0.42 - 0.2)  # the stern is past the far rim
        self.assertLessEqual(most, 3)
        self.assertEqual(lines[-1]["thrusters_pct"], [0.0] * 6)

    def assert_passes(self, mission, lines, most, crossing):
        self.assertEqual(mission.mode, DONE, f"{mission.reason} | {phases(lines)}")
        self.assertIn(BLIND, phases(lines))
        self.assertTrue(crossing, "never reached the hoop")
        self.assertLess(max(crossing), 0.0128, f"radial offset in the band up to {max(crossing) * 1000:.1f} mm")
        self.assertLessEqual(most, 3)

    def test_launch_heading_off_the_axis_is_corrected_by_parallax(self):
        # Facing the hoop from 0.2 m to port of its axis: the line of sight is about 12 deg off the axis.
        mission, _, lines, most, crossing = run_hoop(start=(-1.45, 0.25, -0.40), yaw_deg=14.0)
        self.assert_passes(mission, lines, most, crossing)
        swayed = [line["sway_sent_N"] for line in lines if line["hoop_phase"] == POINT and line["sway_sent_N"]]
        self.assertTrue(swayed and max(swayed) > 0)  # to starboard, toward the axis line
        committed = next(line for line in lines if line["hoop_phase"] == COMMIT)
        # The gyro's heading starts at 0 at launch, 14 deg right of the axis: the axis is at -14 deg in it.
        self.assertAlmostEqual(committed["axis_yaw_deg"], -14.0, delta=3.0)

    def test_no_hoop_backs_up_twice_then_sweeps_wider_in_place(self):
        mission, plant, lines, most, _ = run_hoop(hoop=None, seconds=230, hold_seconds=200.0)
        order = phases(lines)
        self.assertEqual(order.count(BACK_UP), 2, order)
        backing = [line for line in lines if line["hoop_phase"] == BACK_UP]
        self.assertTrue(all(line["surge_sent_N"] <= 0 for line in backing))
        self.assertLess(plant.p[0], -1.45 - 0.2)  # it went backward along the launch heading
        self.assertTrue(mission.wide)
        self.assertGreater(max(line["scan_offset_deg"] for line in lines), 45)  # wider than the +-40 deg sweeps
        self.assertEqual(order[-1], DONE)
        self.assertLessEqual(most, 3)

    def test_sinking_vehicle_learns_the_push_that_holds_height(self):
        # On 2026-12-08 the vehicle sank while it swept. 0.1 N here; the blind pass has no height control.
        mission, _, lines, most, crossing = run_hoop(plant_hydro=dict(net_buoyancy_N=-0.1))
        self.assert_passes(mission, lines, most, crossing)
        committed = next(line for line in lines if line["hoop_phase"] == COMMIT)
        self.assertAlmostEqual(committed["height_i_N"], -0.1, delta=0.03)  # learned about 0.1 N up

    def test_noisy_masks_and_missed_frames(self):
        # 8 px of mask jitter (one prototype cell), noisy parallax, 30% of frames without a hoop, a slow sink.
        mission, _, lines, most, crossing = run_hoop(
            plant_hydro=dict(net_buoyancy_N=-0.02), camera=dict(jitter_px=8, parallax_sigma=.1, drop=.3))
        self.assert_passes(mission, lines, most, crossing)

    def test_wrong_focal_length(self):
        # The mission assumes 1283 px (flat port); a dome would keep about 965 px, so every range is 33% long.
        mission, _, lines, most, crossing = run_hoop(camera=dict(focal=965.0))
        self.assert_passes(mission, lines, most, crossing)

    def test_light_barely_damped_yaw_that_drifts(self):
        # The statue tests' tank model from 2026-12-07 and 12-08.
        mission, _, lines, most, crossing = run_hoop(
            plant_hydro=dict(i_eff=[0.029, 0.070, 0.04], ang_drag_lin=[0.08, 0.12, 0.02],
                             ang_drag_quad=[0.10, 0.18, 0.02]), gyro_noise=0.01, yaw_drift_Nm=0.002)
        self.assert_passes(mission, lines, most, crossing)


class DownSonarTest(unittest.TestCase):
    """The down sonar during the search: 15% of pings true, 5% junk, the rest no echo."""

    TANK_SONAR = dict(valid=0.15, junk=0.05)

    def search_heights(self, sonar, buoyancy):
        # It starts only 0.2 m above the search height: a 2 s descent, not the 4 s set for a surface start.
        mission, plant, lines, most, _ = run_hoop(hoop=None, seconds=150, hold_seconds=130.0, descend_s=2.0,
                                                  plant_hydro=dict(net_buoyancy_N=buoyancy), sonar=sonar)
        searching = [line for line in lines if line["hoop_phase"] in (SCAN, BACK_UP)]
        self.assertLessEqual(most, 3)
        return mission, plant, searching

    def test_sinking_vehicle_holds_the_search_height(self):
        mission, plant, _ = self.search_heights(self.TANK_SONAR, -0.03)
        self.assertGreater(mission.sonar.counts["accepted"], 5)
        self.assertGreater(mission.sonar.counts["jump"] + mission.sonar.counts["unconfirmed"], 0)  # junk caught
        self.assertAlmostEqual(-plant.p[2], 0.20, delta=0.06)  # centre height at the end
        self.assertLess(mission.height_i, -0.005)  # learned to push up
        _, plant, _ = self.search_heights(None, -0.03)
        self.assertLess(-plant.p[2], 0.12)  # without readings it sinks toward the floor

    def test_floating_vehicle_holds_the_search_height(self):
        mission, plant, _ = self.search_heights(self.TANK_SONAR, 0.03)
        self.assertAlmostEqual(-plant.p[2], 0.20, delta=0.06)
        self.assertGreater(mission.height_i, 0.005)  # learned to push down

    def test_only_the_down_sonar_and_only_when_asked(self):
        stab = Stabilizer(P.make_params())
        mission = HoopMission(stab, SimpleNamespace(poll=lambda: []))
        self.assertEqual(stab.sonar_listener, mission._on_sonar)
        mission._on_sonar(0, 0.30, 0.1)  # front sonar: ignored
        mission._on_sonar(1, 0.30, 0.1)  # left sonar: ignored
        self.assertEqual(sum(mission.sonar.counts.values()), 0)
        mission._on_sonar(2, 0.10, 0.1)
        self.assertEqual(mission.sonar.counts["unconfirmed"], 1)
        args = argparse.Namespace(mode="hoop", no_sonar=True, attitude_bandwidth=None, hold_height=None,
                                  hold_seconds=200.0, start_delay=1.0, push_down=0.0, push_up=0.0, still_seconds=2.0,
                                  buoyancy=None, camera_focal=FOCAL, scan_lift=None, min_push=0.1, yaw_sign=1.0,
                                  hoop_pass_speed=0.1, vision_inbox=SimpleNamespace(poll=lambda: []))
        off = controlsd.build_mission(P.make_params(), args)
        self.assertFalse(off.plan.use_sonar)  # --no-sonar
        self.assertIsNone(off.stab.sonar_listener)

    def test_water_depth_echo_is_impossible(self):
        stab = Stabilizer(P.make_params())
        mission = HoopMission(stab, SimpleNamespace(poll=lambda: []))
        mission.mode = SCAN
        for t in (1.0, 1.3, 1.6):
            stab.last_step = t
            mission._on_sonar(2, 0.81, 0.05)  # 0.90 m: the steady false echo of the 2026-12-09 21:57 run
        self.assertEqual(mission.sonar.counts["impossible"], 3)
        self.assertIsNone(mission.sonar.height(1.6))

    def test_search_height_is_gentle_both_ways_and_stays_off_the_floor(self):
        stab = Stabilizer(P.make_params())
        mission = HoopMission(stab, SimpleNamespace(poll=lambda: []))
        plan = mission.plan
        mission.mode = SCAN
        self.assertAlmostEqual(mission._height_push(1.0), plan.search_sink_N)  # no sonar: sink gently
        for t, height in ((2.0, 0.45), (2.3, 0.45)):  # accepted at 0.45 m: too high
            stab.last_step = t
            mission._on_sonar(2, height - 0.095, 0.0)
        self.assertGreater(mission._height_push(2.4), 0)
        self.assertLessEqual(mission._height_push(2.5), plan.height_down_N + mission.height_i + 1e-9)
        for t in (10.0, 10.3):  # 0.10 m: near the floor, under floor_guard_m
            stab.last_step = t
            mission._on_sonar(2, 0.10 - 0.095 + 0.03, 0.0)
        mission.sonar.track = (10.3, 0.10)
        self.assertLess(mission._height_push(10.4), 0)  # up, gently
        self.assertGreaterEqual(mission._height_push(10.5), -plan.height_up_N + mission.height_i - 1e-9)

    def test_shortest_down_reading_is_kept_and_printed(self):
        stab = Stabilizer(P.make_params())
        mission = HoopMission(stab, SimpleNamespace(poll=lambda: []))
        mission._on_sonar(2, 0.05, 0.0)  # before the run: out of the water, not counted
        self.assertIsNone(mission.floor_min)
        mission.mode = SCAN
        with contextlib.redirect_stdout(io.StringIO()) as out:
            for t, r in ((1.0, 0.40), (1.3, None), (1.6, 0.31), (1.9, 0.35)):
                stab.last_step = t
                mission._on_sonar(2, r, 0.0)
            mission._enter(DONE, 2.0, "test")
        self.assertAlmostEqual(mission.floor_min[0], 0.31)
        self.assertIn("shortest distance to the floor this run 0.310 m", out.getvalue())
        self.assertEqual(mission.log_fields()["down_sonar_min_m"], 0.31)

    def test_junk_alone_never_moves_it(self):
        mission, _, searching = self.search_heights(dict(valid=0.0, junk=0.05), 0.0)
        self.assertEqual(mission.sonar.counts["accepted"], 0)
        self.assertTrue(all(line["height_push_N"] <= mission.plan.search_sink_N + 1e-9 for line in searching))

    def test_pass_still_works_with_the_sonar_on(self):
        mission, _, lines, most, crossing = run_hoop(plant_hydro=dict(net_buoyancy_N=-0.03), sonar=self.TANK_SONAR)
        self.assertEqual(mission.mode, DONE, f"{mission.reason} | {phases(lines)}")
        self.assertTrue(crossing)
        self.assertLess(max(crossing), 0.0128, f"radial offset up to {max(crossing) * 1000:.1f} mm")
        self.assertLessEqual(most, 3)


if __name__ == "__main__":
    unittest.main()
