"""Tank edge run: go down to the floor, forward to the front wall, left to the left wall, then surface.

The tank is a rectangular box. Seen from the vehicle at the start, the front
wall is about 7 ft (2.13 m) ahead, the floor about 3 ft (0.91 m) below and
the left wall about 3 ft (0.91 m) to port. The run only moves toward those
three walls; it never drives back or to starboard on purpose.

It uses the Stabilizer's own position control. The position filter puts the
front wall at x = 0, the left wall at y = 0 and the floor at z = 0, predicts
the motion from the thrust each thruster gave (its thrust curve and the
hydro mass and drag values), and corrects it with the front, left and down
sonars. The heading at the start is taken as square to the walls, so start
the run with the vehicle pointing at the front wall.

Legs, in order (--legs changes the order or leaves one out):
  ACQUIRE   hold level and heading, thrusters on attitude only, until each
            sonar the legs need has a fix (or ACQUIRE_S passes)
  DOWN      lower the target to `floor` metres from the down sonar to the floor
  FORWARD   move the target to `front` metres from the front sonar to the wall
  LEFT      move the target to `left` metres from the left sonar to the wall
  CORNER    hold all three for CORNER_S seconds
  SURFACE   let go of front and left, raise the target to the starting depth
  DONE      thrusters off

Each target moves at `speed` m/s, 0.05 by default. The leg gives the
controller that speed as Target.velocity, so it damps the speed error, not
the speed, and feeds the drag at that speed forward. controlsd limits the push
to 0.8 N forward, 0.6 N sideways and 0.8 N vertical. A leg ends when its axis is within
ARRIVE_M of the goal and slower than ARRIVE_SPEED for ARRIVE_HOLD_S, or
when its time runs out (the distance at `speed`, plus LEG_SPARE_S); the run
then goes on to the next leg and notes it. An axis with no sonar fix for 3 s
gets no position force (the filter drops it) and its target stops moving, so
the vehicle never pushes toward a wall it cannot see. Each axis already held
keeps its target through the later legs.

A leg that runs out of time leaves its axis held where the vehicle got to.
At most control.max_active_thrusters (3, or --max-active) run at once, and
level comes first: while T3-T5 level the vehicle, T1 and T2 may get no slot,
so a horizontal leg can pause until it is level.

Only a stale IMU, a failed ESP32 link, control loop overruns or a pressure
rise in the enclosure stop the run early. Every stop turns all thrusters off.
"""

import math

import numpy as np

from .control import Target
from .estimation import SONAR_DOWN, SONAR_FRONT, SONAR_LEFT
from .supervisor import ABORT, DISARMED, DONE, START_DELAY, SURFACE_CAL

FEET = 0.3048
LEGS = ("down", "forward", "left")
AXIS = {"forward": 0, "left": 1, "down": 2}
SENSOR_OF_AXIS = {0: SONAR_FRONT, 1: SONAR_LEFT, 2: SONAR_DOWN}
STILL_GYRO_STD = 0.035  # rad/s
MAX_SETTLE_S = 10.0  # floating at the surface it bobs and never passes STILL_GYRO_STD
ACQUIRE_S = 3.0  # most it waits for a sonar the legs need
ARRIVE_M = 0.05
ARRIVE_SPEED = 0.015
EDGE_SPEED = 0.05  # m/s, about 2 inches a second
EDGE_MAX_FORCE_N = (0.8, 0.6, 0.8)  # forward, sideways, vertical push limit for the position control
ARRIVE_HOLD_S = 2.0
LEG_SPARE_S = 30.0
CORNER_S = 10.0
MIN_STANDOFF_M = 0.15


def sensor_range_to_position(axis, range_m, params):
    """Wall-frame position of the vehicle when its sonar on `axis` reads range_m, level and square."""
    offset = params["sonar"]["positions_m"][SENSOR_OF_AXIS[axis]]
    if axis == 0:
        return -(range_m + offset[0])   # front wall at x = 0, vehicle at x < 0
    if axis == 1:
        return range_m - offset[1]      # left wall at y = 0, vehicle at y > 0; sensor sits at -y
    return -(range_m + offset[2])       # floor at z = 0, vehicle at z < 0


def position_to_sensor_range(axis, position, params):
    offset = params["sonar"]["positions_m"][SENSOR_OF_AXIS[axis]]
    if axis == 0:
        return -position - offset[0]
    if axis == 1:
        return position + offset[1]
    return -position - offset[2]


class TankEdges:
    """Mission for controlsd: arms itself, then runs the legs with no link."""

    exit_on_done = True

    def __init__(self, stabilizer, start_delay_s=10.0, still_s=5.0, speed_m_s=EDGE_SPEED,
                 floor_m=0.25, front_m=0.30, left_m=0.30, legs=LEGS,
                 expected_m=(7 * FEET, 3 * FEET, 3 * FEET), imu_timeout_s=0.05,
                 max_overruns=3, max_pressure_rise_hPa=20.0):
        self.stab = stabilizer
        self.start_delay_s, self.still_s = float(start_delay_s), float(still_s)
        self.speed = float(speed_m_s)
        self.standoff = {0: max(MIN_STANDOFF_M, front_m), 1: max(MIN_STANDOFF_M, left_m),
                         2: max(MIN_STANDOFF_M, floor_m)}
        self.legs = [leg for leg in legs if leg in LEGS]
        self.expected = dict(zip((0, 1, 2), expected_m))  # front, left, down sonar ranges at the start
        self.imu_timeout_s = imu_timeout_s
        self.max_overruns = max_overruns
        self.max_pressure_rise_hPa = max_pressure_rise_hPa
        self.mode = DISARMED
        self.mode_since = 0.0
        self.reason = ""
        self.step_index = None     # leg number in the log
        self.leg = None
        self.leg_since = 0.0
        self.leg_deadline = math.inf
        self.arrived_since = None
        self.settle_since = None
        self.gyro_samples, self.accel_samples = [], []
        self.last_info = None
        self.controlling = False
        self.held = [False, False, False]  # axes with a target to hold
        self.start_position = None
        self.last_step_at = None
        self.notes = []            # one line per leg, for the log and the .out file
        self.first_range = [None, None, None]

    # Interface used by controlsd -----------------------------------------------

    def _enter(self, mode, now, reason=""):
        self.mode, self.mode_since, self.reason = mode, now, reason

    def arm(self, now):
        if self.mode == DISARMED:
            self._enter(START_DELAY, now, f"tank edges: {', '.join(self.legs)} after {self.start_delay_s:g} s; "
                                          "put the vehicle in the water pointing at the front wall")

    def abort(self, now, reason):
        if self.mode != ABORT:
            self.controlling = False
            self._enter(ABORT, now, reason)

    def record_imu(self, gyro_rad_s, accel_g):
        if self.mode == SURFACE_CAL:
            self.gyro_samples.append(np.asarray(gyro_rad_s, dtype=float))
            self.accel_samples.append(np.asarray(accel_g, dtype=float))

    def _fault(self, health):
        if health.imu_age_s > self.imu_timeout_s:
            return f"IMU sample {health.imu_age_s * 1000:.0f} ms old"
        if not health.link_ok:
            return "ESP32 link failed"
        if health.overruns_in_row >= self.max_overruns:
            return "control loop overran"
        if health.enclosure_pressure_rise_hPa > self.max_pressure_rise_hPa:
            return "enclosure pressure rose: possible leak"
        return None

    def step(self, now, health):
        dt = 0.0 if self.last_step_at is None else min(0.1, now - self.last_step_at)
        self.last_step_at = now
        if self.mode not in (DISARMED, DONE, ABORT):
            fault = self._fault(health)
            if fault:
                self.abort(now, fault)
        if self.mode == START_DELAY and now - self.mode_since >= self.start_delay_s:
            self.gyro_samples, self.accel_samples = [], []
            self.settle_since = now
            self._enter(SURFACE_CAL, now, "settling: thrusters off, measuring gyro bias")
        elif self.mode == SURFACE_CAL and now - self.mode_since >= self.still_s:
            self._finish_settling(now)
        if self.mode in (DISARMED, START_DELAY, SURFACE_CAL, DONE, ABORT):
            self.controlling = False
            return self.stab.idle(now)
        self._run_leg(now, dt)
        if self.mode in (DONE, ABORT):
            self.controlling = False
            return self.stab.idle(now)
        self.controlling = True
        percents, self.last_info = self.stab.step(now)
        return percents

    # Setup ---------------------------------------------------------------------

    def _finish_settling(self, now):
        moving = (len(self.gyro_samples) > 10
                  and np.max(np.std(self.gyro_samples, axis=0)) > STILL_GYRO_STD)
        if moving and now - self.settle_since < MAX_SETTLE_S:
            self.gyro_samples, self.accel_samples = [], []
            self._enter(SURFACE_CAL, now, "moving: waiting for it to settle")
            return
        stab = self.stab
        if len(self.gyro_samples) > 10:
            stab.attitude.bias = np.mean(self.gyro_samples, axis=0)
            # Heading zero is the heading now: the vehicle points at the front wall.
            stab.attitude.initialize(np.mean(self.accel_samples, axis=0), 0.0)
        stab.reset_control()
        stab.healthy[:] = True
        stab.control_yaw = True
        stab.cancel_buoyancy_force = False
        stab.buoyancy_feedforward = False   # balanced: no buoyancy torque to feed forward
        stab.target = Target(position=np.zeros(3), yaw=0.0, hold_yaw=True, position_axes=(False, False, False))
        note = f" (still moving after {MAX_SETTLE_S:g} s; bias taken anyway)" if moving else ""
        self._start_leg("acquire", now, "holding level and heading until each sonar has a fix" + note)

    # Legs ----------------------------------------------------------------------

    def _start_leg(self, leg, now, text=""):
        order = ["acquire"] + self.legs + ["corner", "surface"]
        self.leg = leg
        self.step_index = order.index(leg)
        self.leg_since = now
        self.arrived_since = None
        self.leg_deadline = math.inf
        stab = self.stab
        pos = stab.position
        if leg in AXIS:
            axis = AXIS[leg]
            goal = sensor_range_to_position(axis, self.standoff[axis], stab.params)
            distance = abs(goal - (pos.position[axis] if pos.initialized[axis] else goal))
            self.leg_deadline = now + distance / self.speed + LEG_SPARE_S
            self.goal = goal
            text = text or (f"to {self.standoff[axis]:.2f} m from the {self._wall(axis)}, "
                            f"{distance:.2f} m away, at {self.speed:.2f} m/s")
        elif leg == "corner":
            self.leg_deadline = now + CORNER_S
            text = text or f"holding the corner for {CORNER_S:g} s"
        elif leg == "surface":
            self.held[0] = self.held[1] = False
            start_z = self.start_position[2] if self.start_position is not None else None
            if start_z is None or not pos.initialized[2]:
                self.goal = None
                text = "no depth fix: thrusters off, the vehicle is left where it is"
            else:
                self.goal = start_z
                distance = abs(start_z - pos.position[2])
                self.leg_deadline = now + distance / self.speed + LEG_SPARE_S
                text = f"letting go of front and left, rising {distance:.2f} m to the starting depth"
        self._enter(leg.upper(), now, f"leg {self.step_index}: {leg}: {text}")

    @staticmethod
    def _wall(axis):
        return ("front wall", "left wall", "floor")[axis]

    def _next_leg(self, now, note):
        self.notes.append(f"{self.leg}: {note}")
        order = ["acquire"] + self.legs + ["corner", "surface"]
        index = order.index(self.leg) + 1
        if index >= len(order):
            self.step_index = None
            self._enter(DONE, now, "run complete; " + "; ".join(self.notes))
            return
        self._start_leg(order[index], now)

    def _hold(self, axis):
        """Start holding an axis where the filter has it now."""
        if not self.held[axis] and self.stab.position.initialized[axis]:
            self.stab.target.position[axis] = self.stab.position.position[axis]
            self.held[axis] = True

    def _move_target(self, axis, dt):
        """Move the target toward the goal at self.speed and tell the controller that speed."""
        target = self.stab.target
        gap = self.goal - target.position[axis]
        step = self.speed * dt
        target.position[axis] += max(-step, min(step, gap))
        if abs(gap) > step:
            target.velocity[axis] = math.copysign(self.speed, gap)

    def _run_leg(self, now, dt):
        stab = self.stab
        pos = stab.position
        target = stab.target
        for axis in range(3):
            if pos.initialized[axis] and self.first_range[axis] is None:
                self.first_range[axis] = position_to_sensor_range(axis, pos.position[axis], stab.params)
        leg = self.leg
        # Each leg sets the speed of the one axis whose target is moving.
        target.velocity = np.zeros(3)
        if leg == "acquire":
            needed = {AXIS[leg] for leg in self.legs} | {2}   # down is needed to surface
            if all(pos.initialized[a] for a in needed) or now - self.leg_since > ACQUIRE_S:
                self.start_position = pos.position.copy()
                for axis in range(3):
                    self._hold(axis)
                seen = []
                for axis, name in ((0, "front"), (1, "left"), (2, "down")):
                    first = self.first_range[axis]
                    seen.append(f"{name} {'no fix' if first is None else f'{first:.2f} m'} "
                                f"(expected {self.expected[axis]:.2f})")
                self._next_leg(now, "first readings " + ", ".join(seen))
        elif leg in AXIS:
            axis = AXIS[leg]
            for other in range(3):
                if other != axis:
                    self._hold(other)
            if not pos.initialized[axis]:
                # No fix on this axis: no force on it, and the target waits.
                self.held[axis] = False
                self.arrived_since = None
            else:
                if not self.held[axis]:
                    self._hold(axis)
                self._move_target(axis, dt)
                close = (abs(pos.position[axis] - self.goal) < ARRIVE_M
                         and abs(pos.velocity[axis]) < ARRIVE_SPEED and target.position[axis] == self.goal)
                if not close:
                    self.arrived_since = None
                elif self.arrived_since is None:
                    self.arrived_since = now
                elif now - self.arrived_since >= ARRIVE_HOLD_S:
                    reached = position_to_sensor_range(axis, pos.position[axis], stab.params)
                    self._next_leg(now, f"reached, {reached:.2f} m from the {self._wall(axis)} "
                                        f"after {now - self.leg_since:.0f} s")
                    return
            if now >= self.leg_deadline:
                if pos.initialized[axis]:
                    at = position_to_sensor_range(axis, pos.position[axis], stab.params)
                    # Hold where it got to, not the goal it could not reach: chasing it
                    # would keep T3-T5 (or T1, T2) busy and, with the thruster limit,
                    # leave none for the next leg.
                    target.position[axis] = pos.position[axis]
                    self._next_leg(now, f"not reached in time, {at:.2f} m from the {self._wall(axis)}")
                else:
                    self._next_leg(now, f"not reached: no {('front', 'left', 'down')[axis]} sonar fix")
                return
        elif leg == "corner":
            if now >= self.leg_deadline:
                ranges = ", ".join(
                    f"{('front', 'left', 'down')[a]} "
                    + (f"{position_to_sensor_range(a, pos.position[a], stab.params):.2f} m"
                       if pos.initialized[a] else "no fix") for a in range(3))
                self._next_leg(now, "held; " + ranges)
                return
        elif leg == "surface":
            if self.goal is None:
                self._next_leg(now, "skipped, no depth fix")
                return
            if pos.initialized[2]:
                self.held[2] = True
                self._move_target(2, dt)
                if abs(pos.position[2] - self.goal) < ARRIVE_M and target.position[2] == self.goal:
                    self._next_leg(now, f"back at the starting depth after {now - self.leg_since:.0f} s")
                    return
            else:
                self.held[2] = False
            if now >= self.leg_deadline:
                self._next_leg(now, "starting depth not reached in time")
                return
        target.position_axes = tuple(self.held)
