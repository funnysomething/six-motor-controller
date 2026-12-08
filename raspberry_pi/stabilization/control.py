"""Attitude and position control, allocation and output, in one hardware-free step."""

from dataclasses import dataclass, field
import math

import numpy as np

from .allocation import Allocator, ReversalGuard, restoring_wrench, thrust_maps, thruster_matrix
from .estimation import AttitudeFilter, PositionFilter
from .mathutil import q_error_vector, q_from_euler, q_to_R, wrap_pi


@dataclass
class Gains:
    att_kp: np.ndarray
    att_kd: np.ndarray
    att_ki: np.ndarray
    pos_w: float
    damping: float


def derive_gains(params):
    """Pole placement from the identified model, section 3.5 of the design."""
    control, hydro = params["control"], params["hydro"]
    w, z = control["attitude_bandwidth_rad_s"], control["damping"]
    inertia = np.asarray(hydro["i_eff"], dtype=float)
    drag = np.asarray(hydro["ang_drag_lin"], dtype=float)
    kp = inertia * w * w
    kd = np.maximum(0.0, 2 * z * w * inertia - drag)
    ki = kp * w * 0.2
    return Gains(kp, kd, ki, control["position_bandwidth_rad_s"], z)


@dataclass
class Target:
    """Wall-frame position (m) and attitude (rad). None holds the current value."""
    position: np.ndarray = None
    yaw: float = None
    roll: float = 0.0
    pitch: float = 0.0
    hold_yaw: bool = True
    position_axes: tuple = (True, True, True)
    # Wall-frame speed (m/s) the target position is moving at, or None for a
    # still target. With it the damping acts on the speed error, and drag at
    # that speed is fed forward, so a moving target does not leave the vehicle
    # far behind.
    velocity: np.ndarray = None


@dataclass
class StepInfo:
    forces: np.ndarray = field(default_factory=lambda: np.zeros(6))
    percents: list = field(default_factory=lambda: [0.0] * 6)
    scales: list = field(default_factory=list)
    attitude_error: np.ndarray = field(default_factory=lambda: np.zeros(3))
    position_error: np.ndarray = field(default_factory=lambda: np.zeros(3))


class Stabilizer:
    def __init__(self, params):
        self.params = params
        self.B = thruster_matrix(params)
        self.maps = thrust_maps(params)
        # A blocked thruster reverses once the opposite demand passes 5% of its force.
        threshold = [abs(m.to_percent(0.05 * max(abs(v) for v in m.limits()))) for m in self.maps]
        self.guard = ReversalGuard(reversal_s=params["motor"]["reversal_s"], threshold_pct=threshold)
        self.attitude = AttitudeFilter()
        self.attitude.bias = np.asarray(params["imu"]["gyro_bias_rad_s"], dtype=float).copy()
        self.position = PositionFilter(valid_beam_rad=math.radians(params["sonar"]["valid_beam_deg"]))
        self.gains = derive_gains(params)
        self.healthy = np.ones(6, bool)
        self.target = Target()
        # False leaves net buoyancy uncancelled; only torques are fed forward.
        self.cancel_buoyancy_force = True
        # False drops the buoyancy torque feedforward too, for when the hydro
        # values are defaults; the attitude integral then trims the offset.
        self.buoyancy_feedforward = True
        # False keeps the attitude integral at zero: proportional and rate
        # terms only, so a held tilt gives a steady push that does not grow.
        self.use_integral = True
        # False gives no yaw torque: for runs where the thrusters that can turn
        # the vehicle are off.
        self.control_yaw = True
        # Largest torque the attitude integral may add, roll, pitch, yaw (Nm).
        self.integral_limit_Nm = np.array([0.2, 0.2, 0.05])
        control = params["control"]
        # Tilt errors under the deadband give no torque and do not grow the
        # integral, so a vehicle at rest near level leaves the thrusters off.
        self.attitude_deadband = math.radians(control.get("attitude_deadband_deg", 2.0))
        # Thrust under this many newtons is sent as zero: any nonzero force
        # becomes at least the motor deadband in PWM, so noise would spin it.
        self.min_thrust = control.get("min_thrust_N", 0.02)
        # At most this many thrusters run in one step, to limit the current draw.
        self.max_active = int(control.get("max_active_thrusters", 3))
        self.integral = np.zeros(3)
        self.gyro = np.zeros(3)
        self.applied_forces = np.zeros(6)
        self.last_step = None
        self.last_imu = None
        self.last_torque = np.zeros(3)
        self.sonar_listener = None
        self._rebuild_allocator()

    def _rebuild_allocator(self):
        limits = np.array([m.limits() for m in self.maps])
        self.allocator = Allocator(self.B, limits[:, 0], limits[:, 1])

    def set_thrust_scale(self, scale):
        for m in self.maps:
            m.scale = scale
        self._rebuild_allocator()

    # Sensor input ---------------------------------------------------------

    def imu(self, now, gyro_rad_s, accel_g, mag=None):
        dt = 0.0 if self.last_imu is None else max(0.0, min(0.1, now - self.last_imu))
        self.last_imu = now
        self.gyro = np.asarray(gyro_rad_s, dtype=float)
        self.attitude.update(dt, gyro_rad_s, accel_g)
        if mag is not None and self.params["imu"]["mag_trusted"]:
            self.attitude.update_mag(now, mag)

    def sonar(self, sensor, range_m, age_s=0.0):
        """range_m is None when the sonar reported no echo."""
        if self.sonar_listener is not None:
            self.sonar_listener(sensor, range_m, age_s)
        if range_m is None:
            return "none"
        cfg = self.params["sonar"]
        return self.position.update_sonar(sensor, range_m, self.attitude.q,
                                          cfg["positions_m"][sensor], cfg["axes"][sensor], age_s)

    # Targets --------------------------------------------------------------

    def hold_here(self, axes=(True, True, True), hold_yaw=True):
        self.target = Target(position=self.position.position.copy(), yaw=self.attitude.yaw,
                             hold_yaw=hold_yaw, position_axes=tuple(axes))
        # The attitude integral is kept: it holds the trim against an off-centre
        # buoyancy, and clearing it lets the vehicle fall back to its resting tilt.

    def reset_control(self):
        self.integral[:] = 0

    # Model ----------------------------------------------------------------

    def model_acceleration(self, q, forces):
        """World acceleration predicted from thrust, gravity, buoyancy and drag."""
        hydro = self.params["hydro"]
        R = q_to_R(q)
        v_body = R.T @ self.position.velocity
        force = (self.B[:3] @ forces + restoring_wrench(self.params, q)[:3]
                 - np.asarray(hydro["drag_lin"]) * v_body
                 - np.asarray(hydro["drag_quad"]) * v_body * np.abs(v_body))
        return R @ (force / np.asarray(hydro["m_eff"]))

    # Control step ---------------------------------------------------------

    def step(self, now, control_position=True, control_attitude=True, extra_wrench=None):
        """One 50 Hz control step. Returns signed motor percents and details."""
        dt = 0.02 if self.last_step is None else max(1e-3, min(0.1, now - self.last_step))
        self.last_step = now
        q = self.attitude.q
        self.position.predict(dt, self.model_acceleration(q, self.applied_forces))
        info = StepInfo()
        hydro = self.params["hydro"]
        R = q_to_R(q)
        g = self.gains

        torque = np.zeros(3)
        if control_attitude:
            yaw_ref = self.target.yaw if self.target.yaw is not None else self.attitude.yaw
            if not self.target.hold_yaw:
                yaw_ref = self.attitude.yaw
            q_ref = q_from_euler(self.target.roll, self.target.pitch, yaw_ref)
            error = q_error_vector(q, q_ref)
            limit = self.params["control"]["max_tilt_rate_rad_s"] / self.params["control"]["attitude_bandwidth_rad_s"]
            error = np.clip(error, -limit, limit)
            error = np.sign(error) * np.maximum(np.abs(error) - self.attitude_deadband, 0.0)
            rate = self.gyro - self.attitude.bias
            torque = -g.att_kp * error - g.att_kd * rate - g.att_ki * self.integral
            if not self.control_yaw:
                torque[2] = 0.0
            info.attitude_error = error
            self.last_torque = torque
        force_body = np.zeros(3)
        if control_position and self.target.position is not None:
            axes = np.array(self.target.position_axes, dtype=float)
            initialized = np.array(self.position.initialized, dtype=float)
            active = axes * initialized
            error_w = self.position.position - self.target.position
            limit = self.params["control"]["max_speed_m_s"] / g.pos_w
            error_w = np.clip(error_w, -limit, limit) * active
            m_world = R @ np.diag(hydro["m_eff"]) @ R.T
            v_ref = (np.zeros(3) if self.target.velocity is None
                     else np.asarray(self.target.velocity, dtype=float) * active)
            accel_w = (-(g.pos_w ** 2) * error_w - 2 * g.damping * g.pos_w * (self.position.velocity - v_ref)
                       - self.position.disturbance)
            # Axes with no position fix still get velocity damping only when initialized.
            accel_w *= np.maximum(active, 0)
            v_ref_body = R.T @ v_ref
            drag_ff = (np.asarray(hydro["drag_lin"]) * v_ref_body
                       + np.asarray(hydro["drag_quad"]) * v_ref_body * np.abs(v_ref_body))
            force_body = R.T @ (m_world @ accel_w) + drag_ff
            force_body = np.clip(force_body, -np.asarray(self.params["control"]["max_force_N"]),
                                 np.asarray(self.params["control"]["max_force_N"]))
            info.position_error = error_w

        ff = -restoring_wrench(self.params, q)
        if not self.cancel_buoyancy_force:
            ff[:3] = 0.0
        if not self.buoyancy_feedforward:
            ff[:] = 0.0
        levels = [
            ff + np.array([0, 0, 0, torque[0], torque[1], 0]),
            np.array([0, 0, force_body[2], 0, 0, 0]),
            np.array([0, 0, 0, 0, 0, torque[2]]),
            np.array([force_body[0], force_body[1], 0, 0, 0, 0]),
        ]
        if extra_wrench is not None:
            levels.append(np.asarray(extra_wrench, dtype=float))
        available = self.guard.available(now) & self.healthy
        forces, scales = self.allocator.solve(levels, available)
        blocked = np.array([not self.guard.passes(now, i, m.to_percent(f))
                            for i, (m, f) in enumerate(zip(self.maps, forces))])
        if (blocked & available).any():
            # Let the other thrusters cover what a blocked one cannot give.
            available = available & ~blocked
            forces, scales = self.allocator.solve(levels, available)
        if np.count_nonzero(np.abs(forces) >= self.min_thrust) > self.max_active:
            # Keep the thrusters with the largest demand and solve again with
            # only those, so they cover as much of the wrench as they can.
            keep = np.zeros(len(forces), bool)
            keep[np.argsort(-np.abs(forces))[:self.max_active]] = True
            forces, scales = self.allocator.solve(levels, available & keep)
        if control_attitude:
            # Freeze the integrators while the attitude level is saturated.
            if scales[0] >= 0.999 and self.use_integral:
                self.integral += info.attitude_error * dt
                # Limit the integral torque, not the integral: enough for a 6 mm
                # buoyancy offset in roll and pitch, and for reaction torque in yaw.
                limit = self.integral_limit_Nm / np.maximum(g.att_ki, 1e-9)
                self.integral = np.clip(self.integral, -limit, limit)
            if not self.target.hold_yaw:
                self.integral[2] = 0
        forces = np.where(np.abs(forces) < self.min_thrust, 0.0, forces)
        percents = [m.to_percent(f) for m, f in zip(self.maps, forces)]
        percents = self._limit_active(percents)
        percents = self.guard.update(now, percents)
        self.applied_forces = np.array([m.to_force(p) for m, p in zip(self.maps, percents)])
        info.forces, info.percents, info.scales = forces, percents, scales
        return percents, info

    def _limit_active(self, percents):
        """Zero all but the max_active largest percents."""
        running = [i for i, p in enumerate(percents) if p]
        if len(running) <= self.max_active:
            return percents
        keep = set(sorted(running, key=lambda i: -abs(percents[i]))[:self.max_active])
        return [p if i in keep else 0.0 for i, p in enumerate(percents)]

    def report_sent(self, percents):
        """Thruster-order percents the output layer actually sent this step.

        The output layer can hold a motor at zero while it waits out a
        reversal. The position model and the calibration fits then need the
        thrust that went out, not the thrust that was asked for.
        """
        self.applied_forces = np.array([m.to_force(p) for m, p in zip(self.maps, percents)])

    def idle(self, now):
        """Thrusters off, estimators still running."""
        dt = 0.02 if self.last_step is None else max(1e-3, min(0.1, now - self.last_step))
        self.last_step = now
        self.applied_forces = np.zeros(6)
        self.position.predict(dt, self.model_acceleration(self.attitude.q, self.applied_forces))
        self.guard.update(now, [0.0] * 6)
        return [0.0] * 6
