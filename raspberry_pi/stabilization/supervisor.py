"""Mission modes and abort rules for a hold-one-spot run (design section 3.6).

The operator arms over Wi-Fi at the surface. Wi-Fi does not work underwater,
so nothing here depends on the link after arming. Every abort zeroes the
thrusters and latches; positive buoyancy brings the vehicle up.
"""

from dataclasses import dataclass, field
import math

import numpy as np

from .control import Target
from .estimation import SONAR_DOWN
from .mathutil import q_to_R

DISARMED, START_DELAY, SURFACE_CAL, DESCEND, HOLD, DONE, ABORT = (
    "DISARMED", "START_DELAY", "SURFACE_CAL", "DESCEND", "HOLD", "DONE", "ABORT")


@dataclass
class Health:
    """Filled by the runtime each control step."""
    imu_age_s: float = 0.0
    link_ok: bool = True
    sonar_age_s: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    sonar_range_m: list = field(default_factory=lambda: [None, None, None])
    overruns_in_row: int = 0
    enclosure_pressure_rise_hPa: float = 0.0


@dataclass
class RunPlan:
    hold_height_m: float = 0.40
    hold_seconds: float = 60.0
    start_delay_s: float = 5.0
    surface_cal_s: float = 10.0
    descend_timeout_s: float = 30.0
    min_clearance_m: float = 0.10
    max_tilt_rad: float = math.radians(30)
    imu_timeout_s: float = 0.05
    down_sonar_timeout_s: float = 2.0
    # At the surface an untrimmed vehicle can hang tilted past the sonar beam,
    # so DESCEND first levels it and allows this long for a down echo.
    first_fix_timeout_s: float = 5.0
    level_tilt_rad: float = math.radians(3)
    level_hold_s: float = 1.0
    max_pressure_rise_hPa: float = 20.0
    max_overruns: int = 3
    # Without sonar: hold roll, pitch and heading only, skip the sonar checks,
    # and do not cancel buoyancy, so the vehicle floats unless pushed down.
    use_sonar: bool = True
    push_down_N: float = 0.0
    # Tilt held outside the deadband this long, without improving by
    # stall_tilt_change_rad, means the thrusters are not moving the vehicle:
    # out of water, or a thruster or its power has failed.
    stall_s: float = 5.0
    stall_tilt_change_rad: float = math.radians(1)


class Supervisor:
    def __init__(self, stabilizer, plan=None):
        self.stab = stabilizer
        self.plan = plan or RunPlan()
        self.mode = DISARMED
        self.mode_since = 0.0
        self.reason = ""
        self.gyro_samples = []
        self.accel_samples = []
        self._last_descend = None
        self._level_since = None
        self._levelled_at = None
        self.last_info = None

    def _enter(self, mode, now, reason=""):
        self.mode, self.mode_since = mode, now
        if reason:
            self.reason = reason

    def arm(self, now):
        if self.mode in (DISARMED, DONE):
            self._enter(START_DELAY, now)

    def abort(self, now, reason):
        if self.mode != ABORT:
            self._enter(ABORT, now, reason)

    def record_imu(self, gyro_rad_s, accel_g):
        """The runtime passes every IMU sample here as well as to the stabilizer."""
        if self.mode == SURFACE_CAL:
            self.gyro_samples.append(np.asarray(gyro_rad_s, dtype=float))
            self.accel_samples.append(np.asarray(accel_g, dtype=float))

    def _check(self, now, health):
        plan = self.plan
        if health.imu_age_s > plan.imu_timeout_s:
            return f"IMU sample {health.imu_age_s * 1000:.0f} ms old"
        if not health.link_ok:
            return "ESP32 link failed"
        if health.overruns_in_row >= plan.max_overruns:
            return "control loop overran"
        if health.enclosure_pressure_rise_hPa > plan.max_pressure_rise_hPa:
            return "enclosure pressure rose: possible leak"
        roll, pitch, _ = self.stab.attitude.euler
        if max(abs(roll), abs(pitch)) > plan.max_tilt_rad:
            return f"tilt {math.degrees(max(abs(roll), abs(pitch))):.0f} deg"
        if self.mode in (DESCEND, HOLD) and plan.use_sonar:
            levelling = self.mode == DESCEND and (
                self._levelled_at is None or now - self._levelled_at < plan.first_fix_timeout_s)
            if health.sonar_age_s[SONAR_DOWN] > plan.down_sonar_timeout_s and not levelling:
                return "down sonar stale"
            for sensor, value in enumerate(health.sonar_range_m):
                if value is not None and value < plan.min_clearance_m:
                    return f"sonar {sensor + 1} reads {value * 100:.0f} cm"
        return None

    def step(self, now, health):
        """Returns signed motor percents for this control step."""
        if self.mode in (START_DELAY, SURFACE_CAL, DESCEND, HOLD):
            fault = self._check(now, health)
            if fault:
                self.abort(now, fault)
        elapsed = now - self.mode_since
        plan = self.plan
        if self.mode == START_DELAY and elapsed >= plan.start_delay_s:
            self.gyro_samples, self.accel_samples = [], []
            self._enter(SURFACE_CAL, now)
        elif self.mode == SURFACE_CAL and elapsed >= plan.surface_cal_s:
            if len(self.gyro_samples) > 10:
                self.stab.attitude.bias = np.mean(self.gyro_samples, axis=0)
                self.stab.attitude.initialize(np.mean(self.accel_samples, axis=0), self.stab.attitude.yaw)
            self.stab.reset_control()
            # Hold attitude only until the down sonar gives a height fix.
            self.stab.target = Target(yaw=self.stab.attitude.yaw)
            self._last_descend = None
            self._level_since = self._levelled_at = None
            if plan.use_sonar:
                self._enter(DESCEND, now)
            else:
                self._start_hold_without_sonar(now)
        elif self.mode == DESCEND:
            self._descend(now)
            if elapsed > plan.descend_timeout_s:
                reason = "descent timed out"
                scales = self.last_info.scales if self.last_info else []
                if scales and scales[0] < 0.99:
                    # Levelling was cut back: a vertical thruster is at its limit.
                    limit = self.stab.params["motor"]["max_percent"]
                    reason += (f": vertical thrusters at the {limit:.0f}% motor limit; trim the vehicle"
                               " to float level and nearer neutral buoyancy")
                self.abort(now, reason)
        extra = None
        if self.mode == HOLD:
            extra = self.hold_step(now, elapsed)

        if self.mode in (DESCEND, HOLD):
            percents, self.last_info = self.stab.step(now, extra_wrench=extra)
            stall = self._stall(now)
            if stall:
                self.abort(now, stall)
                return self.stab.idle(now)
            return self.override_outputs(now, percents)
        return self.stab.idle(now)

    def _start_hold_without_sonar(self, now):
        self.stab.cancel_buoyancy_force = False
        # Without the calibration dive the buoyancy offset is a guess.
        self.stab.buoyancy_feedforward = bool(self.stab.params["hydro"].get("verified"))
        self._enter(HOLD, now, "no sonar: holding attitude only")

    def _stall(self, now):
        """A reason to stop when the attitude correction moves nothing, else None."""
        error = self.last_info.attitude_error[:2] if self.last_info else np.zeros(2)
        roll, pitch, _ = self.stab.attitude.euler
        tilt = max(abs(roll), abs(pitch))
        if not np.any(error):
            self._stall_since = None
            return None
        if getattr(self, "_stall_since", None) is None:
            self._stall_since, self._stall_tilt = now, tilt
            return None
        if self._stall_tilt - tilt >= self.plan.stall_tilt_change_rad:
            self._stall_since, self._stall_tilt = now, tilt  # it is levelling
            return None
        if now - self._stall_since >= self.plan.stall_s:
            return (f"tilt stayed at {math.degrees(tilt):.1f} deg for {self.plan.stall_s:.0f} s while the "
                    "thrusters pushed: out of water, or a thruster or its power is not working")
        return None

    def hold_step(self, now, elapsed):
        """Hold the spot for the planned time. Returns an extra test wrench or None."""
        if elapsed >= self.plan.hold_seconds:
            self._enter(DONE, now, "hold complete")
        if not self.plan.use_sonar and self.plan.push_down_N:
            # Body Z points down: positive pushes down, negative (--push-up) pushes up.
            return np.array([0, 0, self.plan.push_down_N, 0, 0, 0])
        return None

    def override_outputs(self, now, percents):
        """Calibration tests replace thruster outputs here."""
        return percents

    def _descend(self, now):
        """Lower the height target at the speed limit, then hold all axes."""
        stab = self.stab
        goal_z = -self.plan.hold_height_m
        target = stab.target.position
        speed = stab.params["control"]["max_speed_m_s"]
        dt = 0.0 if self._last_descend is None else min(0.1, now - self._last_descend)
        self._last_descend = now
        if self._levelled_at is None:
            # Level first: a tilted vehicle can point its sonars past the walls.
            roll, pitch, _ = stab.attitude.euler
            if max(abs(roll), abs(pitch)) > self.plan.level_tilt_rad:
                self._level_since = None
            elif self._level_since is None:
                self._level_since = now
            elif now - self._level_since >= self.plan.level_hold_s:
                self._levelled_at = now
            return
        if not stab.position.initialized[2]:
            return
        if stab.target.position is None:
            stab.hold_here(axes=(False, False, True))
            target = stab.target.position
        step = speed * dt
        target[2] += max(-step, min(step, goal_z - target[2]))
        if abs(stab.position.position[2] - goal_z) < 0.05 and all(stab.position.initialized):
            stab.hold_here(axes=(True, True, True))
            stab.target.position[2] = goal_z
            self._enter(HOLD, now)


class BenchTest(Supervisor):
    """Out of water: starts still, then pushes back against hand movements.

    The attitude at the end of the surface calibration is the target, so the
    vehicle need not sit exactly level. Tilting or turning it by hand drives
    the thrusters against the movement; putting it back stops them. There is
    no integral, buoyancy feedforward, tilt abort or stall abort: out of water
    the thrusters cannot move the vehicle, and holding it tilted is the test.
    """

    def __init__(self, stabilizer, plan=None):
        plan = plan or RunPlan()
        plan.use_sonar = False
        plan.push_down_N = 0.0
        plan.max_tilt_rad = math.inf
        plan.stall_s = math.inf
        plan.surface_cal_s = 5.0
        super().__init__(stabilizer, plan)

    # Gyro spread over the still period, as in the IMU calibration: a hand
    # resting on it passes, moving it does not.
    STILL_GYRO_STD = 0.035  # rad/s

    def step(self, now, health):
        if (self.mode == SURFACE_CAL and now - self.mode_since >= self.plan.surface_cal_s
                and len(self.gyro_samples) > 10
                and np.max(np.std(self.gyro_samples, axis=0)) > self.STILL_GYRO_STD):
            # Moving during the still period gives a wrong gyro bias and a wrong
            # rest attitude, so start the still period again.
            self.gyro_samples, self.accel_samples = [], []
            self._enter(SURFACE_CAL, now, "moved during the still period: set it down and let go")
        return super().step(now, health)

    def _start_hold_without_sonar(self, now):
        stab = self.stab
        stab.cancel_buoyancy_force = False
        stab.buoyancy_feedforward = False
        stab.use_integral = False
        roll, pitch, yaw = stab.attitude.euler
        stab.target = Target(yaw=yaw, roll=roll, pitch=pitch)
        self._enter(HOLD, now, f"bench: holding roll {math.degrees(roll):+.1f}, pitch {math.degrees(pitch):+.1f} deg "
                               "as it rests; move it by hand")


class Pid:
    """PID with derivative on the measurement rate, output limits and anti-windup.

    update(error, rate, dt): error is target minus measurement; rate is the
    measurement's rate of change. The integral term starts at `start` and
    stops growing while the output is at a limit, unless the error pulls it
    back off that limit.
    """

    def __init__(self, kp, ki, kd, low, high, start=0.0, integral_limit=None):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.low, self.high = low, high
        # The integral alone stays within +-integral_limit, if given, and the output limits.
        limit = math.inf if integral_limit is None else integral_limit
        self.i_low, self.i_high = max(low, -limit), min(high, limit)
        self.integral = min(self.i_high, max(self.i_low, start))
        self.p = self.d = self.output = 0.0

    def update(self, error, rate, dt):
        self.p = self.kp * error
        self.d = -self.kd * rate
        raw = self.p + self.integral + self.d
        self.output = min(self.high, max(self.low, raw))
        unwinds = (raw > self.high and error < 0) or (raw < self.low and error > 0)
        if raw == self.output or unwinds:
            self.integral = min(self.i_high, max(self.i_low, self.integral + self.ki * error * dt))
        return self.output


# Thruster indices (T3, T4, T5): the vertical thrusters.
VERTICAL_THRUSTERS = (2, 3, 4)


class HeightHold(Supervisor):
    """In water: hold level and a height above the floor on the down sonar.

    Only the vertical thrusters T3, T4 and T5 run. They hold roll and pitch,
    and a PID loop on the down sonar sets their combined up or down push.
    They cannot turn the vehicle, so heading is not held.

    This needs only the IMU calibration and the motor map, not the calibration
    dive. The PID integral is the push that cancels buoyancy. It starts at
    the buoyancy given (hydro.net_buoyancy_N unless set; negative sinks) and
    learns the real value. The height target starts where the vehicle is at
    the first sonar reading and moves to the goal at control.max_speed_m_s.

    Aborts, all thrusters off: no down sonar reading for 2 s once it has had
    one (or no reading within 5 s of starting the hold), the down sonar under
    10 cm, or the IMU or ESP32 link failing. controlsd turns off the tilt and
    stall aborts for this mode.
    """

    # Defaults for about 5 kg effective mass, bandwidth near 0.7 rad/s.
    KP_N_PER_M = 2.5
    KI_N_PER_M_S = 0.3
    KD_N_PER_M_S = 2.0
    VELOCITY_SMOOTHING = 0.3  # weight of each new sonar velocity sample

    def __init__(self, stabilizer, plan=None, max_push_up_N=1.4, max_push_down_N=1.0,
                 kp=None, ki=None, kd=None, buoyancy_N=None):
        plan = plan or RunPlan()
        # This class checks the down sonar itself; the parent's sonar checks
        # expect the dive's position filter and all three sonars.
        plan.use_sonar = False
        plan.push_down_N = 0.0
        super().__init__(stabilizer, plan)
        self.max_up, self.max_down = max_push_up_N, max_push_down_N
        self.gains = (self.KP_N_PER_M if kp is None else kp,
                      self.KI_N_PER_M_S if ki is None else ki,
                      self.KD_N_PER_M_S if kd is None else kd)
        self.buoyancy_N = (float(stabilizer.params["hydro"]["net_buoyancy_N"])
                           if buoyancy_N is None else buoyancy_N)
        self.goal_m = plan.hold_height_m
        self.pid = None
        self.target_m = None
        self.height_m = None
        self.velocity_m_s = 0.0
        self.measured_at = None
        self.push_N = 0.0  # upward push from the PID loop
        self.last_hold = None
        self.health = Health()

    @property
    def integral_N(self):
        """The upward push that cancels buoyancy, as learned so far."""
        return self.pid.integral if self.pid else -self.buoyancy_N

    def step(self, now, health):
        self.health = health
        return super().step(now, health)

    def _check(self, now, health):
        fault = super()._check(now, health)
        if fault or self.mode != HOLD:
            return fault
        age = health.sonar_age_s[SONAR_DOWN]
        if self.height_m is None:
            if now - self.mode_since > self.plan.first_fix_timeout_s:
                return "no down sonar reading: check the sonar map and that it points at the floor"
        elif age > self.plan.down_sonar_timeout_s:
            return "down sonar stale"
        down = health.sonar_range_m[SONAR_DOWN]
        if down is not None and down < self.plan.min_clearance_m:
            return f"down sonar reads {down * 100:.0f} cm"
        return None

    def _start_hold_without_sonar(self, now):
        stab = self.stab
        stab.cancel_buoyancy_force = False
        stab.buoyancy_feedforward = bool(stab.params["hydro"].get("verified"))
        stab.healthy[:] = False
        stab.healthy[list(VERTICAL_THRUSTERS)] = True
        stab.control_yaw = False
        stab.target = Target(yaw=stab.attitude.yaw, hold_yaw=False)
        kp, ki, kd = self.gains
        # Positive buoyancy floats, so the push that cancels it is downward.
        self.pid = Pid(kp, ki, kd, low=-self.max_down, high=self.max_up, start=-self.buoyancy_N)
        self.target_m = self.height_m = self.measured_at = self.last_hold = None
        self.velocity_m_s = 0.0
        self._enter(HOLD, now, f"height hold on T3, T4, T5: going to {self.goal_m:.2f} m above the floor, "
                               f"PID kp {kp} ki {ki} kd {kd}, buoyancy {self.buoyancy_N:+.2f} N")

    def _read_height(self, now):
        """Tilt-corrected down sonar height, and its rate, from each new reading."""
        health = self.health
        down = health.sonar_range_m[SONAR_DOWN]
        if down is None:
            return
        measured_at = now - health.sonar_age_s[SONAR_DOWN]
        if self.measured_at is not None and measured_at <= self.measured_at + 1e-6:
            return
        roll, pitch, _ = self.stab.attitude.euler
        height = down * math.cos(roll) * math.cos(pitch)
        if self.height_m is not None:
            dt = measured_at - self.measured_at
            if dt > 0:
                rate = (height - self.height_m) / dt
                a = self.VELOCITY_SMOOTHING
                self.velocity_m_s = (1 - a) * self.velocity_m_s + a * rate
        self.height_m, self.measured_at = height, measured_at

    def hold_step(self, now, elapsed):
        if elapsed >= self.plan.hold_seconds:
            self._enter(DONE, now, "hold complete")
        dt = 0.0 if self.last_hold is None else min(0.1, now - self.last_hold)
        self.last_hold = now
        self._read_height(now)
        if self.height_m is None:
            return np.zeros(6)  # level only until the first down reading
        if self.target_m is None:
            self.target_m = self.height_m
        step = self.stab.params["control"]["max_speed_m_s"] * dt
        self.target_m += max(-step, min(step, self.goal_m - self.target_m))
        # Positive error: too low, so push up. Body Z points down.
        self.push_N = self.pid.update(self.target_m - self.height_m, self.velocity_m_s, dt)
        return np.array([0, 0, -self.push_N, 0, 0, 0])


GRAVITY_M_S2 = 9.81


class ImuHeightHold(HeightHold):
    """Height hold with no sonar: the same PID on T3, T4 and T5, fed from the IMU.

    Nothing measures height, so the accelerometer stands in. Its vertical
    reading, with the still period's reading taken as zero, integrates to a
    vertical speed and then to a height change since the hold started. Both
    leak back toward zero, because accelerometer bias would otherwise make
    them run away. The vehicle therefore resists rising and sinking, and the
    integral still learns the push that cancels buoyancy, but the depth it
    holds drifts slowly. The goal is the depth where the hold starts.
    """

    VELOCITY_LEAK_S = 3.0
    HEIGHT_LEAK_S = 20.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.goal_m = 0.0
        self.last_accel = None
        self.reference_g = None

    def record_imu(self, gyro_rad_s, accel_g):
        super().record_imu(gyro_rad_s, accel_g)
        self.last_accel = np.asarray(accel_g, dtype=float)

    def _check(self, now, health):
        # No sonar checks: only the IMU, link, overrun, leak and tilt rules.
        return Supervisor._check(self, now, health)

    def _start_hold_without_sonar(self, now):
        # At rest the accelerometer reads gravity: its size, with this IMU's
        # bias, is the reference for no vertical acceleration.
        samples = self.accel_samples or ([self.last_accel] if self.last_accel is not None else [])
        self.reference_g = float(np.linalg.norm(np.mean(samples, axis=0))) if samples else 1.0
        super()._start_hold_without_sonar(now)
        self.goal_m = 0.0
        self.height_m, self.velocity_m_s, self.measured_at = 0.0, 0.0, now
        kp, ki, kd = self.gains
        self.reason = (f"IMU height hold on T3, T4, T5, no sonar: holding the depth where it starts, "
                       f"PID kp {kp} ki {ki} kd {kd}, buoyancy {self.buoyancy_N:+.2f} N")

    def _read_height(self, now):
        if self.last_accel is None or self.measured_at is None:
            return
        dt = min(0.1, max(0.0, now - self.measured_at))
        self.measured_at = now
        # Body Z points down; at rest the vertical specific force is -1 g.
        R = q_to_R(self.stab.attitude.q)
        down_accel = ((R @ self.last_accel)[2] + self.reference_g) * GRAVITY_M_S2
        self.velocity_m_s += (-down_accel - self.velocity_m_s / self.VELOCITY_LEAK_S) * dt
        self.height_m += (self.velocity_m_s - self.height_m / self.HEIGHT_LEAK_S) * dt


class SonarImuHeightHold(HeightHold):
    """Height hold on the down sonar and the IMU together, for a balanced, neutrally buoyant vehicle.

    The down sonar gives about 3 readings a second and sometimes none for
    seconds; the accelerometer gives 100 a second but drifts. The estimate of
    height above the floor and vertical speed runs on the accelerometer every
    control step, and each sonar reading pulls it back: height, speed and the
    accelerometer's vertical bias are corrected by fixed fractions of the
    difference. The difference is taken against the estimate at the time the
    reading was measured, so its age does not matter.

    A reading further from the estimate than GATE_M plus GATE_GROWTH_M_S for
    each second since the last accepted one is dropped, unless three dropped
    readings in a row agree with each other within GATE_M: then the floor
    really moved (a step, a slope, a different target) and the estimate
    restarts at the new height.

    The hold starts from the median of the down readings taken in the still
    period, when the thrusters are off and the sonar works best. Without
    any, it waits for two readings that agree within CONFIRM_M, so one bad
    reading cannot become the start height.

    With no accepted reading, in stages:
      under COAST_S          the estimate runs on the IMU; nothing changes
      COAST_S to IMU_ONLY_S  no height correction: the IMU height drifts too
                             fast under thrust (40 cm in 6 s on 2026-12-07),
                             so the push is the learned buoyancy push plus
                             damping of the IMU's vertical speed, which leaks
                             to zero over VELOCITY_LEAK_S
      over IMU_ONLY_S        only the learned buoyancy push, and level
    When readings come back after IMU_ONLY_S, two that agree restart the
    estimate at the sonar height, and the target eases back to the goal.

    The goal is --hold-height, or without it the height of the first reading,
    but never under MIN_TARGET_M. The estimate never goes below the floor.
    Neutral buoyancy is assumed: the buoyancy push starts at 0 N (or
    --buoyancy) and the integral that learns it stays within MAX_BUOYANCY_N.

    It never aborts on the sonar. The IMU, ESP32, overrun and leak checks do.
    """

    exit_on_done = True
    COAST_S = 2.0
    IMU_ONLY_S = 10.0
    VELOCITY_LEAK_S = 2.0
    CONFIRM_M = 0.10
    PRE_HOLD_S = 6.0       # still-period readings this recent start the hold
    GAIN_HEIGHT = 0.4      # fraction of the difference added to the height
    GAIN_SPEED = 0.8       # 1/s: speed correction per metre of difference
    GAIN_BIAS = 0.3        # 1/s^2: accelerometer bias correction per metre
    MAX_BIAS = 0.5         # m/s^2
    GATE_M = 0.15
    GATE_GROWTH_M_S = 0.1  # a neutral vehicle seldom moves faster
    MAX_GATE_M = 1.0
    HISTORY_S = 1.5
    MAX_BUOYANCY_N = 0.8   # the learned push is capped at this; 0.3 was reached on 2026-12-07
    MIN_TARGET_M = 0.15    # the target never goes nearer the floor than this

    def __init__(self, *args, hold_start=False, **kwargs):
        kwargs.setdefault("buoyancy_N", 0.0)
        if kwargs["buoyancy_N"] is None:
            kwargs["buoyancy_N"] = 0.0
        super().__init__(*args, **kwargs)
        self.hold_start = hold_start
        self.last_accel = None
        self.reference_g = None
        self.pre_readings = []  # (measured at, tilt-corrected height) before the hold
        self._reset_estimate()

    def _reset_estimate(self):
        self.height_m = self.velocity_m_s = None
        self.bias_m_s2 = 0.0
        self.history = []          # (time, height estimate)
        self.last_fix_at = None    # time of the last accepted reading
        self.last_reading_at = None
        self.last_step_at = None
        self.rejected = []         # recent dropped readings (time, height)
        self.stage = "waiting"
        self.sonar_height_m = None  # newest tilt-corrected reading, accepted or not
        self.accepted = None
        self.candidates = []       # first readings waiting to be confirmed
        self.counts = dict(accepted=0, rejected=0, restarts=0)

    def record_imu(self, gyro_rad_s, accel_g):
        super().record_imu(gyro_rad_s, accel_g)
        self.last_accel = np.asarray(accel_g, dtype=float)

    def _check(self, now, health):
        # No sonar aborts: dropouts are handled in stages.
        return Supervisor._check(self, now, health)

    def step(self, now, health):
        if self.mode in (START_DELAY, SURFACE_CAL):
            self._record_pre_hold(now, health)
        return super().step(now, health)

    def _record_pre_hold(self, now, health):
        down = health.sonar_range_m[SONAR_DOWN]
        if down is None:
            return
        measured_at = now - health.sonar_age_s[SONAR_DOWN]
        if self.pre_readings and measured_at <= self.pre_readings[-1][0] + 1e-6:
            return
        roll, pitch, _ = self.stab.attitude.euler
        self.pre_readings.append((measured_at, down * math.cos(roll) * math.cos(pitch)))
        self.pre_readings = [r for r in self.pre_readings if measured_at - r[0] <= self.PRE_HOLD_S]

    def _start_hold_without_sonar(self, now):
        samples = self.accel_samples or ([self.last_accel] if self.last_accel is not None else [])
        self.reference_g = float(np.linalg.norm(np.mean(samples, axis=0))) if samples else 1.0
        super()._start_hold_without_sonar(now)
        # Balanced: no buoyancy torque feedforward, whatever the hydro section says.
        self.stab.buoyancy_feedforward = False
        kp, ki, kd = self.gains
        self.pid = Pid(kp, ki, kd, low=-self.max_down, high=self.max_up, start=-self.buoyancy_N,
                       integral_limit=max(self.MAX_BUOYANCY_N, abs(self.buoyancy_N)))
        self._reset_estimate()
        recent = [r for r in self.pre_readings if now - r[0] <= self.PRE_HOLD_S]
        start = ""
        if len(recent) >= 2:
            height = float(np.median([h for _, h in recent[-7:]]))
            self.last_step_at = now
            self._start_at(height, recent[-1][0], now, restart=False)
            self.last_reading_at = recent[-1][0]
            self.counts["accepted"] += 1
            start = f", starting at {height:.2f} m from {len(recent)} still readings"
        kp, ki, kd = self.gains
        goal = "the height where it starts" if self.hold_start else f"{self.goal_m:.2f} m above the floor"
        self.reason = (f"height hold on the down sonar and IMU, T3, T4, T5: going to {goal}{start}, "
                       f"PID kp {kp} ki {ki} kd {kd}, buoyancy {self.buoyancy_N:+.2f} N")

    def _up_accel(self):
        R = q_to_R(self.stab.attitude.q)
        # Body Z points down; at rest the vertical specific force is -1 g.
        return -((R @ self.last_accel)[2] + self.reference_g) * GRAVITY_M_S2

    def _predict(self, now):
        if self.last_step_at is None:
            self.last_step_at = now
            return
        dt = min(0.1, max(0.0, now - self.last_step_at))
        self.last_step_at = now
        if self.height_m is None or self.last_accel is None:
            return
        accel = self._up_accel() - self.bias_m_s2
        if self.stage == "imu only":
            accel -= self.velocity_m_s / self.VELOCITY_LEAK_S
        self.velocity_m_s += accel * dt
        self.height_m += self.velocity_m_s * dt
        if self.height_m < 0.0:
            # It cannot be below the floor: the IMU has drifted, so stop there.
            self.height_m = 0.0
            self.velocity_m_s = max(0.0, self.velocity_m_s)
        self.history.append((now, self.height_m))
        while self.history and self.history[0][0] < now - self.HISTORY_S:
            self.history.pop(0)

    def _estimate_at(self, when):
        for t, h in reversed(self.history):
            if t <= when:
                return h
        return self.history[0][1] if self.history else self.height_m

    def _start_at(self, height, measured_at, now, restart):
        self.height_m, self.velocity_m_s = height, 0.0
        self.history = [(now, height)]
        self.last_fix_at = measured_at
        self.rejected = []
        if restart:
            self.counts["restarts"] += 1
        if self.hold_start and not restart and self.target_m is None:
            # Without --hold-height the goal is this first height, kept through restarts.
            self.goal_m = max(self.MIN_TARGET_M, height)
        if restart or self.target_m is None:
            # Start the target here and ease it to the goal, so a restart does not jump the push.
            self.target_m = max(self.MIN_TARGET_M, height)

    def _read_height(self, now):
        self._predict(now)
        health = self.health
        down = health.sonar_range_m[SONAR_DOWN]
        self.accepted = None
        if down is not None:
            measured_at = now - health.sonar_age_s[SONAR_DOWN]
            if self.last_reading_at is None or measured_at > self.last_reading_at + 1e-6:
                self.last_reading_at = measured_at
                roll, pitch, _ = self.stab.attitude.euler
                self._take(down * math.cos(roll) * math.cos(pitch), measured_at, now)
        since = math.inf if self.last_fix_at is None else now - self.last_fix_at
        if self.height_m is None:
            self.stage = "waiting"
        elif since < self.COAST_S:
            self.stage = "sonar"
        elif since < self.IMU_ONLY_S:
            self.stage = "imu only"
        else:
            self.stage = "level only"

    def _take(self, height, measured_at, now):
        self.sonar_height_m = height
        if self.height_m is None or self.stage == "level only":
            # Start or restart only on two readings that agree, so one bad
            # reading (2.34 m among 0.80 m ones on 2026-12-07) cannot set the height.
            self.candidates = [c for c in self.candidates if measured_at - c[0] < 3.0] + [(measured_at, height)]
            if len(self.candidates) >= 2 and abs(self.candidates[-1][1] - self.candidates[-2][1]) < self.CONFIRM_M:
                self._start_at(height, measured_at, now, restart=self.height_m is not None)
                self.candidates = []
                self.counts["accepted"] += 1
                self.accepted = True
            else:
                self.accepted = False
            return
        error = height - self._estimate_at(measured_at)
        gate = min(self.MAX_GATE_M, self.GATE_M + self.GATE_GROWTH_M_S * (measured_at - self.last_fix_at))
        if abs(error) > gate:
            self.counts["rejected"] += 1
            self.accepted = False
            self.rejected = [r for r in self.rejected if measured_at - r[0] < 3.0] + [(measured_at, height)]
            heights = [h for _, h in self.rejected[-3:]]
            if len(heights) == 3 and max(heights) - min(heights) < self.GATE_M:
                self._start_at(height, measured_at, now, restart=True)
            return
        self.counts["accepted"] += 1
        self.accepted = True
        gap = max(0.05, min(1.0, measured_at - self.last_fix_at))
        self.height_m += self.GAIN_HEIGHT * error
        self.velocity_m_s += self.GAIN_SPEED * error
        self.bias_m_s2 = max(-self.MAX_BIAS, min(self.MAX_BIAS, self.bias_m_s2 - self.GAIN_BIAS * error * gap))
        self.history = [(t, h + self.GAIN_HEIGHT * error) for t, h in self.history]
        self.last_fix_at = measured_at

    def hold_step(self, now, elapsed):
        if elapsed >= self.plan.hold_seconds:
            self._enter(DONE, now, "hold complete")
        dt = 0.0 if self.last_hold is None else min(0.1, now - self.last_hold)
        self.last_hold = now
        self._read_height(now)
        if self.height_m is None or self.stage == "level only":
            # No height: only the learned buoyancy push, and level.
            self.push_N = self.pid.integral
            return np.array([0, 0, -self.push_N, 0, 0, 0])
        if self.stage == "imu only":
            # No height correction from the drifting IMU height: damp the
            # vertical speed on top of the learned buoyancy push.
            pid = self.pid
            pid.p, pid.d = 0.0, -pid.kd * self.velocity_m_s
            self.push_N = min(pid.high, max(pid.low, pid.integral + pid.d))
            return np.array([0, 0, -self.push_N, 0, 0, 0])
        if self.target_m is None:
            self.target_m = max(self.MIN_TARGET_M, self.height_m)
        step = self.stab.params["control"]["max_speed_m_s"] * dt
        self.target_m += max(-step, min(step, self.goal_m - self.target_m))
        self.push_N = self.pid.update(self.target_m - self.height_m, self.velocity_m_s, dt)
        return np.array([0, 0, -self.push_N, 0, 0, 0])


class TiltHold(Supervisor):
    """In water, no sonar: hold roll and pitch level on T3, T4 and T5 only.

    Nothing holds height or heading. The vertical thrusters give only the
    torques that level the vehicle, so their pushes cancel and add no net
    up or down force: the vehicle rises or sinks by its own buoyancy.
    controlsd turns off the tilt and stall aborts for this mode.
    """

    def __init__(self, stabilizer, plan=None):
        plan = plan or RunPlan()
        plan.use_sonar = False
        plan.push_down_N = 0.0
        super().__init__(stabilizer, plan)

    def _start_hold_without_sonar(self, now):
        stab = self.stab
        stab.cancel_buoyancy_force = False
        stab.buoyancy_feedforward = bool(stab.params["hydro"].get("verified"))
        stab.healthy[:] = False
        stab.healthy[list(VERTICAL_THRUSTERS)] = True
        stab.control_yaw = False
        stab.target = Target(yaw=stab.attitude.yaw, hold_yaw=False)
        self._enter(HOLD, now, "tilt hold on T3, T4, T5: roll and pitch only, no height or heading")


RUN = "RUN"


class ManualRun:
    """Run each thruster at a set percent for a set time, then stop. No control loop.

    Percents are in thruster order T1-T6. Positive is each thruster's positive
    force: T1 and T2 push forward, T3, T4 and T5 lift the vehicle (water
    blown down), T6 pushes to starboard. Polarity and the motor map are
    applied here, so the same number means the same push on every thruster.
    Arm runs the set percents for run_seconds after the start delay; it can be
    armed again after DONE or ABORT. Set percents and run_seconds change at
    any time, also during a run. At most control.max_active_thrusters run: the
    largest setpoints win. Aborts on a stale IMU or a failed ESP32 link.
    """

    def __init__(self, stabilizer, plan=None, run_seconds=5.0):
        self.stab = stabilizer
        self.plan = plan or RunPlan()
        self.run_seconds = run_seconds
        self.setpoints = [0.0] * 6
        self.mode = DISARMED
        self.mode_since = 0.0
        self.reason = ""
        self.last_info = None

    def _enter(self, mode, now, reason=""):
        self.mode, self.mode_since, self.reason = mode, now, reason

    def arm(self, now):
        if self.mode in (DISARMED, DONE, ABORT):
            self._enter(START_DELAY, now, f"running {self.setpoints} % for {self.run_seconds:g} s")

    def abort(self, now, reason):
        if self.mode != ABORT:
            self._enter(ABORT, now, reason)

    def record_imu(self, gyro_rad_s, accel_g):
        pass

    def set_percent(self, thruster, percent):
        limit = self.stab.params["motor"]["max_percent"]
        self.setpoints[thruster - 1] = max(-limit, min(limit, float(percent)))

    def _motor_percents(self):
        """Setpoints with each thruster's direction convention and polarity applied."""
        out = []
        for value, thrust_map in zip(self.setpoints, self.stab.maps):
            sign = 1 if value > 0 else -1
            out.append(abs(value) * sign * thrust_map.forward_sign * thrust_map.polarity if value else 0.0)
        return out

    def step(self, now, health):
        if self.mode in (START_DELAY, RUN):
            if health.imu_age_s > self.plan.imu_timeout_s:
                self.abort(now, f"IMU sample {health.imu_age_s * 1000:.0f} ms old")
            elif not health.link_ok:
                self.abort(now, "ESP32 link failed")
        if self.mode == START_DELAY and now - self.mode_since >= self.plan.start_delay_s:
            self._enter(RUN, now, f"running for {self.run_seconds:g} s")
        if self.mode == RUN and now - self.mode_since >= self.run_seconds:
            self._enter(DONE, now, "run complete")
        self.stab.idle(now)
        # The same limit on running thrusters as the control loop.
        return self.stab._limit_active(self._motor_percents()) if self.mode == RUN else [0.0] * 6
