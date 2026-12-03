"""Manual six-axis drive: surge, sway, heave, roll, pitch and yaw demands to motor speeds.

Each axis is a body-axis force or torque (FRD: +X forward, +Y right, +Z down).
The thruster matrix B gives the wrench of each thruster, so the forces for a
unit demand on one axis are a column of B's inverse. That column includes the
cross-coupling the geometry needs: the sway thruster sits below the centre and
also rolls the vehicle, so a sway demand adds a small counter-roll from the
front vertical thrusters.

Full scale on one axis alone drives the busiest thruster of that axis to the
power limit. When several axes together ask for more, every force shrinks by
the same factor, so the direction of motion is kept.
"""

import copy

import numpy as np

from .allocation import thrust_maps, thruster_matrix, to_pi_order

AXES = ("surge", "sway", "heave", "roll", "pitch", "yaw")
# Below this fraction of a thruster's limit a force is rounding or propeller
# reaction-torque trim. The thrust curve would turn it into about 20% PWM.
MIN_FORCE_FRACTION = 0.05


class ManualMixer:
    def __init__(self, params, power_percent=100.0):
        self.params = copy.deepcopy(params)
        B = thruster_matrix(self.params)
        if np.linalg.matrix_rank(B) < 6:
            raise ValueError("The thruster layout cannot move the vehicle in all six axes")
        self.per_axis = np.linalg.inv(B)  # column k: thruster forces for one unit of axis k
        self.set_power(power_percent)

    def set_power(self, power_percent):
        """Highest PWM percent any motor gets, 1 to 100."""
        if not 1 <= power_percent <= 100:
            raise ValueError("Power must be 1 to 100 percent")
        self.params["motor"]["max_percent"] = float(power_percent)
        self.maps = thrust_maps(self.params)
        limits = np.array([m.limits() for m in self.maps])
        self.low, self.high = limits[:, 0], limits[:, 1]
        # The same scale in both directions, so + and - on an axis match.
        symmetric = np.minimum(self.high, -self.low)
        with np.errstate(divide="ignore"):
            ratio = np.where(np.abs(self.per_axis) > 1e-9,
                             symmetric[:, None] / np.abs(self.per_axis), np.inf)
        self.full_scale = ratio.min(axis=0)  # newtons or newton-metres at demand 1

    def forces(self, demand):
        """Thruster forces T1..T6 for six demands from -1 to 1, in AXES order."""
        demand = np.clip(np.asarray(demand, dtype=float), -1.0, 1.0)
        forces = self.per_axis @ (demand * self.full_scale)
        use = np.where(forces > 0, forces / self.high, forces / self.low)
        worst = use.max(initial=0.0)
        if worst > 1:
            forces = forces / worst
        forces[np.abs(forces) < MIN_FORCE_FRACTION * self.high] = 0.0
        return forces

    def wrench(self, demand):
        """The force and torque the demand asks for, in AXES order."""
        return thruster_matrix(self.params) @ self.forces(demand)

    def pi_speeds(self, demand):
        """Signed integer percents for Pi motors 1-6, as MotorController.set_speeds takes them."""
        percents = [m.to_percent(f) for m, f in zip(self.maps, self.forces(demand))]
        return tuple(max(-100, min(100, v)) for v in to_pi_order(percents, self.params))
