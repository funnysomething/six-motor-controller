"""Low-speed rigid-body plant for closed-loop tests, ported from the browser simulator.

It models added mass, linear and quadratic drag, buoyancy with a centre of
buoyancy offset, partial immersion at the surface, first-order thruster lag,
the 7 x 3 x 3 ft tank walls, and the three sonars as specular reflectors.
Coriolis terms are left out; speeds stay below 0.2 m/s.
"""

import math

import numpy as np

from .allocation import thrust_maps, thruster_matrix
from .mathutil import E_Z, GRAVITY, q_from_euler, q_from_rotvec, q_mul, q_normalize, q_to_R

TANK = (2.13, 0.91, 0.91)  # length along x, width along y, water depth


class Plant:
    def __init__(self, params, position=(-1.0, 0.45, -0.40), euler=(0.0, 0.0, 0.0), seed=0,
                 gyro_bias=(0.0, 0.0, 0.0), sonar_sigma=0.002, half_height=0.05):
        self.params = params
        self.B = thruster_matrix(params)
        self.maps = thrust_maps(params)
        self.rng = np.random.default_rng(seed)
        self.p = np.array(position, dtype=float)
        self.v = np.zeros(3)  # body
        self.q = q_from_euler(*euler)
        self.w = np.zeros(3)  # body
        self.forces = np.zeros(6)
        self.command = [0.0] * 6
        self.external_force_w = np.zeros(3)
        self.external_torque_b = np.zeros(3)
        self.accel_w = np.zeros(3)
        self.gyro_bias = np.array(gyro_bias, dtype=float)
        self.sonar_sigma = sonar_sigma
        self.half_height = half_height
        self.mag_world = np.array([math.cos(math.radians(60)), 0.0, math.sin(math.radians(60))])
        self.time = 0.0

    def set_percents(self, percents):
        self.command = list(percents)

    def submerged_fraction(self):
        surface = -TANK[2]
        return float(np.clip((self.p[2] - surface + self.half_height) / (2 * self.half_height), 0, 1))

    def step(self, dt):
        hydro = self.params["hydro"]
        tau = self.params["motor"]["tau_s"]
        target = np.array([m.to_force(c) for m, c in zip(self.maps, self.command)])
        self.forces += (target - self.forces) * min(1.0, dt / tau)
        frac = self.submerged_fraction()
        R = q_to_R(self.q)
        weight = hydro["mass_kg"] * GRAVITY
        buoyancy = (weight + hydro["net_buoyancy_N"]) * frac
        wrench = self.B @ (self.forces * frac)
        force = (wrench[:3] + R.T @ (E_Z * (weight - buoyancy) + self.external_force_w)
                 - np.asarray(hydro["drag_lin"]) * self.v
                 - np.asarray(hydro["drag_quad"]) * self.v * np.abs(self.v))
        moment = (wrench[3:] + np.cross(np.asarray(hydro["r_cb_m"]), R.T @ (-E_Z * buoyancy))
                  + self.external_torque_b
                  - np.asarray(hydro["ang_drag_lin"]) * self.w
                  - np.asarray(hydro["ang_drag_quad"]) * self.w * np.abs(self.w))
        accel_b = force / np.asarray(hydro["m_eff"])
        self.v += accel_b * dt
        self.w += moment / np.asarray(hydro["i_eff"]) * dt
        self.q = q_normalize(q_mul(self.q, q_from_rotvec(self.w * dt)))
        R = q_to_R(self.q)
        self.accel_w = R @ accel_b
        self.p += R @ self.v * dt
        self._contacts(R)
        self.time += dt

    def _contacts(self, R):
        lo = np.array([-TANK[0] + 0.15, 0.15, -TANK[2] - 0.2])
        hi = np.array([-0.15, TANK[1] - 0.15, -0.06])
        v_w = R @ self.v
        for axis in range(3):
            if self.p[axis] < lo[axis]:
                self.p[axis], v_w[axis] = lo[axis], max(0.0, v_w[axis])
            elif self.p[axis] > hi[axis]:
                self.p[axis], v_w[axis] = hi[axis], min(0.0, v_w[axis])
        self.v = R.T @ v_w

    # Sensors ----------------------------------------------------------------

    def imu(self, gyro_noise=0.002, accel_noise=0.003):
        R = q_to_R(self.q)
        gyro = self.w + self.gyro_bias + self.rng.normal(0, gyro_noise, 3)
        accel = R.T @ (self.accel_w - GRAVITY * E_Z) / GRAVITY + self.rng.normal(0, accel_noise, 3)
        return gyro, accel

    def mag(self, noise=0.005):
        return q_to_R(self.q).T @ self.mag_world + self.rng.normal(0, noise, 3)

    def sonar(self, sensor):
        """Range in metres, or None when no echo returns."""
        cfg = self.params["sonar"]
        R = q_to_R(self.q)
        origin = self.p + R @ np.asarray(cfg["positions_m"][sensor], dtype=float)
        beam = R @ np.asarray(cfg["axes"][sensor], dtype=float)
        # (outward normal, a point on the wall): front, back, left, right, floor, surface.
        planes = [((1, 0, 0), (0, 0, 0)), ((-1, 0, 0), (-TANK[0], 0, 0)),
                  ((0, -1, 0), (0, 0, 0)), ((0, 1, 0), (0, TANK[1], 0)),
                  ((0, 0, 1), (0, 0, 0)), ((0, 0, -1), (0, 0, -TANK[2]))]
        best = None
        for normal, point in planes:
            normal, point = np.array(normal, float), np.array(point, float)
            along = beam @ normal
            if along <= 1e-6:
                continue
            distance = normal @ (point - origin) / along
            if distance > 0 and (best is None or distance < best[0]):
                best = (distance, along)
        if best is None:
            return None
        distance, along = best
        half = math.radians(cfg["valid_beam_deg"])
        if along < math.cos(half) or not 0.02 <= distance <= 3.0:
            return None
        perpendicular = distance * along
        return float(perpendicular + self.rng.normal(0, self.sonar_sigma))


class Harness:
    """Runs a stabilizer or supervisor against the plant at the real rates.

    Plant 200 Hz, IMU 100 Hz, compass 10 Hz, control 50 Hz, one sonar
    request every 100 ms in round robin.
    """

    def __init__(self, plant, stabilizer, controller=None, sonar_latency_s=0.06):
        self.plant = plant
        self.stab = stabilizer
        self.controller = controller  # callable(now) -> percents
        self.sonar_latency = sonar_latency_s
        self.now = 0.0
        self.tick = 0
        self.next_sonar = 0
        self.pending = []
        self.last_sonar = [None, None, None]
        self.log = []

    def run(self, seconds, on_step=None):
        steps = int(round(seconds / 0.005))
        for _ in range(steps):
            self.plant.step(0.005)
            self.tick += 1
            self.now = self.tick * 0.005
            if self.tick % 2 == 0:
                gyro, accel = self.plant.imu()
                mag = self.plant.mag() if self.tick % 20 == 0 else None
                self.stab.imu(self.now, gyro, accel, mag)
                if on_step is not None and hasattr(on_step, "imu"):
                    on_step.imu(gyro, accel)
            if self.tick % 20 == 0:
                sensor = self.next_sonar
                self.next_sonar = (sensor + 1) % 3
                self.pending.append((self.now + self.sonar_latency, sensor, self.plant.sonar(sensor)))
            for item in [p for p in self.pending if p[0] <= self.now]:
                self.pending.remove(item)
                _, sensor, value = item
                self.last_sonar[sensor] = (self.now, value)
                self.stab.sonar(sensor, value, self.sonar_latency)
            if self.tick % 4 == 0:
                if self.controller is not None:
                    percents = self.controller(self.now)
                else:
                    percents, _ = self.stab.step(self.now)
                self.plant.set_percents(percents)
                self.log.append((self.now, self.plant.p.copy(), self.plant.q.copy(), list(percents)))
