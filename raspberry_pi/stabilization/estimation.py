"""Attitude filter and wall-frame position Kalman filter."""

import math

import numpy as np

from .mathutil import (E_Z, q_from_euler, q_from_rotvec, q_mul, q_normalize, q_to_R,
                       q_to_euler, wrap_pi)

SONAR_FRONT, SONAR_LEFT, SONAR_DOWN = range(3)
# Wall-frame direction each beam must face, and the state axis it measures.
# Front wall at x = 0 (vehicle x < 0), left wall at y = 0 (vehicle y > 0),
# floor at z = 0 (vehicle z < 0).
WALL_NORMALS = (np.array([1.0, 0, 0]), np.array([0, -1.0, 0]), np.array([0, 0, 1.0]))


class AttitudeFilter:
    """Mahony complementary filter.

    Roll and pitch come from the gyro, corrected by the accelerometer's gravity
    direction. Yaw integrates the gyro. The compass corrects yaw only when the
    calibration marked it trusted and each sample passes the health gates.
    """

    def __init__(self, kp=1.0, ki=0.02, accel_reject_g=0.15, mag_gain=0.05,
                 mag_norm_tolerance=0.2, mag_innovation_rad=math.radians(15),
                 mag_step_rad=math.radians(10)):
        self.q = np.array([1.0, 0, 0, 0])
        self.bias = np.zeros(3)
        self.kp, self.ki = kp, ki
        self.accel_reject_g = accel_reject_g
        self.mag_gain = mag_gain
        self.mag_norm_tolerance = mag_norm_tolerance
        self.mag_innovation = mag_innovation_rad
        self.mag_step = mag_step_rad
        self.mag_offset = None  # compass heading at wall heading zero
        self.last_mag_heading = None
        self.mag_healthy_since = None
        self.initialized = False

    def initialize(self, accel_g, yaw=0.0):
        """Level the filter from one accelerometer sample at rest."""
        down = -np.asarray(accel_g, dtype=float)
        down /= np.linalg.norm(down)
        roll = math.atan2(down[1], down[2])
        pitch = math.atan2(-down[0], math.hypot(down[1], down[2]))
        self.q = q_from_euler(roll, pitch, yaw)
        self.initialized = True

    def update(self, dt, gyro_rad_s, accel_g):
        if not self.initialized:
            self.initialize(accel_g)
        omega = np.asarray(gyro_rad_s, dtype=float) - self.bias
        accel = np.asarray(accel_g, dtype=float)
        norm = np.linalg.norm(accel)
        if norm > 1e-6 and abs(norm - 1.0) < self.accel_reject_g:
            measured_down = -accel / norm
            estimated_down = q_to_R(self.q).T @ E_Z
            error = np.cross(measured_down, estimated_down)
            # The accelerometer says nothing about yaw. Keep its correction
            # out of the gyro bias along the vertical.
            error -= estimated_down * (error @ estimated_down)
            self.bias -= self.ki * error * dt
            omega = omega + self.kp * error
        self.q = q_normalize(q_mul(self.q, q_from_rotvec(omega * dt)))

    def compass_heading(self, mag_body):
        roll, pitch, _ = q_to_euler(self.q)
        tilt = q_to_R(q_from_euler(roll, pitch, 0.0))
        horizontal = tilt @ np.asarray(mag_body, dtype=float)
        return -math.atan2(horizontal[1], horizontal[0])

    def update_mag(self, now, mag_body):
        """Mag is calibrated, field strength 1. Returns True if it was used."""
        norm = float(np.linalg.norm(mag_body))
        heading = self.compass_heading(mag_body)
        step_ok = (self.last_mag_heading is None
                   or abs(wrap_pi(heading - self.last_mag_heading)) < self.mag_step)
        self.last_mag_heading = heading
        healthy = abs(norm - 1.0) < self.mag_norm_tolerance and step_ok
        if not healthy:
            self.mag_healthy_since = None
            return False
        if self.mag_healthy_since is None:
            self.mag_healthy_since = now
        if self.mag_offset is None:
            return False
        innovation = wrap_pi(heading - self.mag_offset - self.yaw)
        if abs(innovation) > self.mag_innovation:
            return False
        self.rotate_yaw(self.mag_gain * innovation)
        return True

    def capture_mag_offset(self, mag_body):
        self.mag_offset = wrap_pi(self.compass_heading(mag_body) - self.yaw)

    def rotate_yaw(self, angle):
        self.q = q_normalize(q_mul(q_from_rotvec(E_Z * angle), self.q))

    def set_yaw(self, yaw):
        self.rotate_yaw(wrap_pi(yaw - self.yaw))

    @property
    def yaw(self):
        return q_to_euler(self.q)[2]

    @property
    def euler(self):
        return q_to_euler(self.q)


class PositionFilter:
    """Linear Kalman filter: position, velocity and disturbance acceleration.

    The caller supplies the modelled acceleration from thrust, buoyancy and
    drag. The disturbance state absorbs whatever that model misses, such as a
    tether pull, and is the position controller's integral action.
    """

    def __init__(self, accel_noise=0.05, disturbance_noise=0.2, sonar_sigma=0.01,
                 gate_sigma=3.0, valid_beam_rad=math.radians(7.5), max_dead_reckon_s=3.0):
        self.s = np.zeros(9)
        self.P = np.diag([1.0] * 3 + [0.04] * 3 + [0.01] * 3)
        self.accel_noise = accel_noise
        self.disturbance_noise = disturbance_noise
        self.sonar_var = sonar_sigma ** 2
        self.gate = gate_sigma ** 2
        self.valid_beam = valid_beam_rad
        self.initialized = [False] * 3
        self.rejected = [0] * 3
        self.consecutive_rejects = [0] * 3
        self.reinit_after = 5
        # Accelerometer-only position drifts by tens of centimetres within
        # seconds, so an axis with no accepted echo for this long loses its fix.
        self.max_dead_reckon = max_dead_reckon_s
        self.since_fix = [math.inf] * 3

    def drop_axis(self, axis):
        self.initialized[axis] = False
        for state, variance in ((axis, 1.0), (axis + 3, 0.04), (axis + 6, 0.01)):
            self.s[state] = 0.0
            self.P[state, :] = 0
            self.P[:, state] = 0
            self.P[state, state] = variance

    @property
    def position(self):
        return self.s[0:3]

    @property
    def velocity(self):
        return self.s[3:6]

    @property
    def disturbance(self):
        return self.s[6:9]

    def predict(self, dt, accel_world):
        I = np.eye(3)
        F = np.eye(9)
        F[0:3, 3:6] = I * dt
        F[3:6, 6:9] = I * dt
        self.s = F @ self.s
        self.s[0:3] += 0.5 * np.asarray(accel_world) * dt * dt
        self.s[3:6] += np.asarray(accel_world) * dt
        Q = np.zeros((9, 9))
        Q[0:3, 0:3] = I * (self.accel_noise ** 2) * dt ** 3 / 3
        Q[0:3, 3:6] = Q[3:6, 0:3] = I * (self.accel_noise ** 2) * dt ** 2 / 2
        Q[3:6, 3:6] = I * (self.accel_noise ** 2) * dt
        Q[6:9, 6:9] = I * (self.disturbance_noise ** 2) * dt
        self.P = F @ self.P @ F.T + Q
        for axis in range(3):
            self.since_fix[axis] += dt
            if self.initialized[axis] and self.since_fix[axis] > self.max_dead_reckon:
                self.drop_axis(axis)

    def beam_valid(self, sensor, q, beam_axis_body):
        beam = q_to_R(q) @ np.asarray(beam_axis_body, dtype=float)
        return float(beam @ WALL_NORMALS[sensor]) >= math.cos(self.valid_beam)

    def update_sonar(self, sensor, range_m, q, sensor_pos_body, beam_axis_body, age_s=0.0):
        """Returns 'ok', 'beam', 'gate' or 'init'."""
        if not self.beam_valid(sensor, q, beam_axis_body):
            return "beam"
        normal = WALL_NORMALS[sensor]
        offset = q_to_R(q) @ np.asarray(sensor_pos_body, dtype=float)
        # range = -(normal . (p + offset)): distance from the sensor to the wall plane.
        h = np.zeros(9)
        h[0:3] = -normal
        h[3:6] = normal * age_s  # the sample describes p - v * age
        predicted = h @ self.s - normal @ offset
        axis = int(np.flatnonzero(normal)[0])
        if not self.initialized[axis]:
            self.s[axis] = -(range_m + normal @ offset) / normal[axis]
            self.P[axis, :] = 0
            self.P[:, axis] = 0
            self.P[axis, axis] = self.sonar_var
            self.initialized[axis] = True
            self.since_fix[axis] = 0.0
            return "init"
        innovation = range_m - predicted
        S = h @ self.P @ h + self.sonar_var
        if innovation * innovation / S > self.gate:
            self.rejected[sensor] += 1
            self.consecutive_rejects[sensor] += 1
            if self.consecutive_rejects[sensor] >= self.reinit_after:
                # The wall agrees with itself and not with the filter: trust it.
                self.initialized[axis] = False
                self.consecutive_rejects[sensor] = 0
            return "gate"
        self.consecutive_rejects[sensor] = 0
        self.since_fix[axis] = 0.0
        K = self.P @ h / S
        self.s = self.s + K * innovation
        self.P = (np.eye(9) - np.outer(K, h)) @ self.P
        return "ok"
