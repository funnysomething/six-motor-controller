"""Thruster geometry, force-to-PWM maps, reversal guard and wrench allocation."""

import math

import numpy as np

from .mathutil import GRAVITY, E_Z, q_to_R


def thruster_matrix(params):
    """B such that wrench [X, Y, Z, K, M, N] = B @ forces."""
    k_q = params["hydro"]["k_q_Nm_per_N"]
    columns = []
    for thruster in params["thrusters"]:
        axis = np.asarray(thruster["axis"], dtype=float)
        axis /= np.linalg.norm(axis)
        position = np.asarray(thruster["position"], dtype=float)
        moment = np.cross(position, axis) + k_q * thruster["spin"] * axis
        columns.append(np.concatenate([axis, moment]))
    return np.array(columns).T


def restoring_wrench(params, q):
    """Static gravity and buoyancy wrench on the vehicle, body axes."""
    hydro = params["hydro"]
    weight = hydro["mass_kg"] * GRAVITY
    buoyancy = weight + hydro["net_buoyancy_N"]
    Rt = q_to_R(q).T
    force = Rt @ (E_Z * (weight - buoyancy))
    moment = np.cross(np.asarray(hydro["r_cb_m"]), Rt @ (-E_Z * buoyancy))
    return np.concatenate([force, moment])


def to_pi_order(percents, params):
    """Thruster-order percents (T1..T6) to motor_control.py order (Pi motors 1..6)."""
    out = [0] * 6
    for thruster, pi_motor in enumerate(params["motor"]["pi_motor"]):
        out[pi_motor - 1] = int(round(percents[thruster]))
    return out


class ThrustMap:
    """Signed force in newtons to signed PWM percent for one thruster.

    Positive percent means DIR forward after `polarity`. The default curve is
    quadratic above the deadband. Calibration can replace it with tables of
    (percent, newtons) measured in each direction.
    """

    def __init__(self, max_forward_N, reverse_ratio, deadband_pct, forward_sign,
                 polarity=1, water_scale=1.0, forward_table=None, reverse_table=None, max_percent=100.0,
                 reverse_scale=1.0):
        self.max_forward = max_forward_N
        self.max_percent = max_percent
        self.reverse_ratio = reverse_ratio
        self.deadband = deadband_pct / 100.0
        self.forward_sign = forward_sign
        self.polarity = polarity
        self.water_scale = water_scale
        # Extra factor on reverse thrust only, for a thruster that is stronger (above 1) or
        # weaker (below 1) in reverse than reverse_ratio says.
        self.reverse_scale = reverse_scale
        self.scale = 1.0  # online battery and wear correction
        self.tables = {1: forward_table, -1: reverse_table}

    def limits(self):
        """(lowest, highest) force in the allocator's sign convention, at `max_percent`."""
        fwd = abs(self.to_force(self.max_percent * self.polarity))
        rev = abs(self.to_force(-self.max_percent * self.polarity))
        return (-rev, fwd) if self.forward_sign > 0 else (-fwd, rev)

    def _gain(self, direction):
        return self.water_scale * self.scale * (1.0 if direction > 0 else self.reverse_scale)

    def _peak(self, direction):
        peak = self.max_forward * self._gain(direction)
        return peak if direction > 0 else peak * self.reverse_ratio

    def to_percent(self, force):
        if abs(force) < 1e-4:
            return 0.0
        direction = 1 if force * self.forward_sign > 0 else -1
        table = self.tables[direction]
        magnitude = abs(force) / self._gain(direction)
        if table:
            pct, newtons = zip(*table)
            percent = float(np.interp(magnitude, newtons, pct))
        else:
            peak = self.max_forward if direction > 0 else self.max_forward * self.reverse_ratio
            x = math.sqrt(min(1.0, magnitude / peak))
            percent = 100.0 * (self.deadband + (1 - self.deadband) * x)
        return direction * self.polarity * min(self.max_percent, percent)

    def to_force(self, percent):
        """Inverse of to_percent, used by the estimator and the simulator."""
        direction = 1 if percent * self.polarity > 0 else -1
        magnitude_pct = abs(percent)
        table = self.tables[direction]
        if magnitude_pct <= 0:
            return 0.0
        if table:
            pct, newtons = zip(*table)
            magnitude = float(np.interp(magnitude_pct, pct, newtons))
        else:
            x = max(0.0, (magnitude_pct / 100.0 - self.deadband) / (1 - self.deadband))
            peak = self.max_forward if direction > 0 else self.max_forward * self.reverse_ratio
            magnitude = peak * x * x
        return direction * self.forward_sign * magnitude * self._gain(direction)


def thrust_maps(params):
    from .params import thruster_caps

    motor = params["motor"]
    caps = thruster_caps(params)
    maps = []
    for i, thruster in enumerate(params["thrusters"]):
        maps.append(ThrustMap(motor["max_forward_N"], motor["reverse_ratio"], motor["deadband_pct"],
                              thruster["forward_sign"], motor["polarity"][i], motor["water_scale"][i],
                              thruster.get("forward_table"), thruster.get("reverse_table"),
                              caps[i], motor["reverse_scale"][i]))
    return maps


class ReversalGuard:
    """Mirror of the hardware reversal pause, so the allocator knows about it.

    A running thruster reverses only after the opposite demand stays above its
    threshold for `hold_s`. It then outputs zero for `reversal_s`, as
    `MotorController` does, and counts as unavailable for that time. Below the
    threshold the opposite demand is blocked and the thruster outputs zero.
    """

    def __init__(self, count=6, reversal_s=0.5, threshold_pct=None, hold_s=0.15):
        self.reversal_s = reversal_s
        self.threshold = list(threshold_pct) if threshold_pct else [30.0] * count
        self.hold_s = hold_s
        self.direction = [0] * count
        self.pending = [0] * count
        self.coast_until = [-math.inf] * count
        self.opposite_since = [None] * count
        self.last_running = [-math.inf] * count

    def available(self, now):
        return np.array([now >= until for until in self.coast_until])

    def passes(self, now, i, pct):
        """True when `pct` would go out unchanged for thruster i right now."""
        if now < self.coast_until[i]:
            return pct == 0
        direction = self.pending[i] or self.direction[i]
        sign = (pct > 0) - (pct < 0)
        return (sign == 0 or direction == 0 or sign == direction
                or now - self.last_running[i] >= self.reversal_s)

    def update(self, now, percents):
        out = []
        for i, pct in enumerate(percents):
            if now < self.coast_until[i]:
                out.append(0.0)
                continue
            if self.pending[i]:
                self.direction[i], self.pending[i] = self.pending[i], 0
                self.last_running[i] = now
            sign = (pct > 0) - (pct < 0)
            if self.passes(now, i, pct):
                if sign:
                    self.direction[i] = sign
                    self.last_running[i] = now
                self.opposite_since[i] = None
                out.append(float(pct))
                continue
            if abs(pct) < self.threshold[i]:
                self.opposite_since[i] = None
            elif self.opposite_since[i] is None:
                self.opposite_since[i] = now
            elif now - self.opposite_since[i] >= self.hold_s:
                self.coast_until[i] = now + self.reversal_s
                self.pending[i] = sign
                self.opposite_since[i] = None
            out.append(0.0)
        return out


class Allocator:
    """Solve B f = wrench level by level, highest priority first.

    Each level is scaled down until every thruster stays inside its limits.
    Unavailable thrusters (failed, or pausing to reverse) are left out and the
    rest solve the reduced system by least squares.
    """

    def __init__(self, B, lower, upper):
        self.B = np.asarray(B, dtype=float)
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self._cache = {}

    def _solver(self, available):
        key = tuple(bool(a) for a in available)
        if key not in self._cache:
            columns = np.flatnonzero(key)
            self._cache[key] = (columns, np.linalg.pinv(self.B[:, columns]))
        return self._cache[key]

    def solve(self, levels, available=None):
        n = self.B.shape[1]
        available = np.ones(n, bool) if available is None else np.asarray(available, bool)
        columns, pinv = self._solver(available)
        forces = np.zeros(n)
        scales = []
        for wrench in levels:
            step = np.zeros(n)
            step[columns] = pinv @ np.asarray(wrench, dtype=float)
            scale = 1.0
            for i in columns:
                if step[i] > 1e-12:
                    scale = min(scale, max(0.0, (self.upper[i] - forces[i]) / step[i]))
                elif step[i] < -1e-12:
                    scale = min(scale, max(0.0, (self.lower[i] - forces[i]) / step[i]))
            forces += scale * step
            scales.append(scale)
        return forces, scales
