"""Vehicle parameters: defaults from the simulator, overridden by calibration.

Every calibration stage writes one section of vehicle_params.json. Defaults are
estimates. `require_verified` stops the vehicle arming on estimates alone.
"""

import copy
import json
from pathlib import Path

SCHEMA = 1

# Positions in metres, body axes. Positive force is along `axis`. Vertical
# thrusters push up for positive force. `forward_sign` is the force sign the
# propeller produces when spinning in its efficient direction: the vertical
# group is mounted so that pushing down is forward, which the positive buoyancy
# bias needs continuously. `spin` is the reaction torque sign along `axis`.
DEFAULT_THRUSTERS = [
    dict(id=1, position=[0.0, 0.104, 0.0], axis=[1, 0, 0], spin=1, forward_sign=1),
    dict(id=2, position=[0.0, -0.104, 0.0], axis=[1, 0, 0], spin=-1, forward_sign=1),
    dict(id=3, position=[0.125, 0.095, 0.0], axis=[0, 0, -1], spin=1, forward_sign=-1),
    dict(id=4, position=[0.125, -0.095, 0.0], axis=[0, 0, -1], spin=-1, forward_sign=-1),
    dict(id=5, position=[-0.125, 0.0, 0.0], axis=[0, 0, -1], spin=-1, forward_sign=-1),
    dict(id=6, position=[0.0, 0.0, 0.065], axis=[0, 1, 0], spin=1, forward_sign=1),
]

DEFAULTS = {
    "schema": SCHEMA,
    "calibration_id": None,
    "imu": {
        # Accelerometer axes to body axes. Gyro and compass use their own
        # rotation when set, because the chips on one board can differ.
        "body_rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "gyro_rotation": None,
        "mag_rotation": None,
        "gyro_bias_rad_s": [0.0, 0.0, 0.0],
        "accel_bias_g": [0.0, 0.0, 0.0],
        "accel_scale": [1.0, 1.0, 1.0],
        "mag_hard": [0.0, 0.0, 0.0],
        "mag_soft": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "mag_motor_comp": [[0.0] * 6 for _ in range(3)],
        "mag_trusted": False,
        "verified": False,
    },
    "sonar": {
        # Front, left, down. Beams along body +X, -Y and +Z.
        "positions_m": [[0.2072, 0.065, 0.0], [0.0, -0.127, 0.0], [0.0, 0.0, 0.095]],
        "axes": [[1, 0, 0], [0, -1, 0], [0, 0, 1]],
        "valid_beam_deg": 7.5,
        "heading_zero_rad": 0.0,
        # ESP32 sensor number (Ultrasonic 1-3 in the motor GUI) for the front,
        # left and down sonar. Depends on which UART each sensor is wired to.
        # 2026-12-07 tank runs: S2 faces down, S3 faces a side, S1 never replied.
        "esp32_sensor": [1, 3, 2],
        "verified": False,
    },
    "thrusters": copy.deepcopy(DEFAULT_THRUSTERS),
    "motor": {
        # BM70 thrust at 28 W is unpublished. 2 N is the simulator estimate.
        "max_forward_N": 2.0,
        # PWM ceiling for every motor, in percent. The controller plans within
        # it and the output layer clamps to it.
        "max_percent": 50.0,
        # Per-thruster PWM ceiling, T1..T6; null takes max_percent. T1 and T2, forward and back, run to 90%
        # since 2026-12-10. --max-percent on a run caps these too.
        "thruster_max_percent": [90.0, 90.0, None, None, None, None],
        "reverse_ratio": 0.8,
        "deadband_pct": 8.0,
        "tau_s": 0.12,
        "reversal_s": 0.5,
        # Pi motor number (motor_control.py order) driving T1..T6, and the sign
        # that makes a Pi command spin it forward. Set by identify_motors.py.
        "pi_motor": [1, 2, 3, 4, 5, 6],  # vehicle map: [4, 5, 2, 6, 1, 3], docs/stabilization-controls.md 8.1
        "map_verified": False,
        "polarity": [1, 1, 1, 1, 1, 1],
        "water_scale": [1.0] * 6,
        # Reverse thrust factor per thruster, on top of reverse_ratio and water_scale.
        # T6 sits 6.5 cm below the centre, so a sideways push also rolls the vehicle.
        # In the 2026-12-07 dof_check run its port (reverse) push rolled it at 25 deg/s^2
        # against 17 for the same starboard push: 1.47 times as strong.
        "reverse_scale": [1.0, 1.0, 1.0, 1.0, 1.0, 1.47],
        "measured_reversal_s": None,
        "verified": False,
    },
    "hydro": {
        "mass_kg": 3.2,
        "net_buoyancy_N": 0.5,  # positive floats
        "r_cb_m": [0.0, 0.0, -0.012],  # centre of buoyancy relative to the centre of gravity
        "m_eff": [3.9, 4.7, 5.0],
        "i_eff": [0.029, 0.070, 0.080],
        "drag_lin": [1.5, 3.5, 4.0],
        "drag_quad": [10.0, 24.0, 30.0],
        "ang_drag_lin": [0.08, 0.12, 0.15],
        "ang_drag_quad": [0.10, 0.18, 0.20],
        "k_q_Nm_per_N": 0.002,
        "verified": False,
    },
    "control": {
        "attitude_bandwidth_rad_s": 3.0,
        "position_bandwidth_rad_s": 0.6,
        "damping": 0.8,
        "max_tilt_rate_rad_s": 0.52,
        "max_speed_m_s": 0.10,
        "max_force_N": [1.5, 1.0, 2.0],
        # Thrusters allowed to run at once, to limit the battery current.
        "max_active_thrusters": 6,  # no cap: every thruster may run at once (2026-12-09)
    },
}

BUOYANCY_TARGET_N = (0.4, 0.8)


def thruster_caps(params):
    """PWM ceiling per thruster, T1..T6: motor.thruster_max_percent, or motor.max_percent where it is null."""
    motor = params["motor"]
    caps = motor.get("thruster_max_percent") or [None] * 6
    return [float(motor["max_percent"] if cap is None else cap) for cap in caps]


def ballast_target(params):
    """(net buoyancy range in newtons, largest horizontal buoyancy offset in metres).

    Below full PWM the vertical thrusters have little force to spare: at the
    50% cap and the 2 N thrust estimate, a vehicle at 0.5 N with a 2 mm offset
    could not descend level in simulation. The target is tighter to match.
    """
    if params["motor"]["max_percent"] < 100:
        return (0.3, 0.5), 0.0015
    return BUOYANCY_TARGET_N, 0.005


def _merge(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def defaults():
    return copy.deepcopy(DEFAULTS)


def make_params(override=None):
    params = defaults()
    if override:
        _merge(params, copy.deepcopy(override))
    validate(params)
    return params


def load(path):
    with open(path) as handle:
        data = json.load(handle)
    if data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {data.get('schema')!r}, expected {SCHEMA}")
    return make_params(data)


def save(params, path, overwrite=False):
    """Write the parameters. Refuses an existing file unless `overwrite` is set.

    The write goes to a temporary file that then replaces the target, so a
    crash or power loss leaves either the old file or the new one, never half.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; choose a new output file")
    validate(params)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(params, indent=2) + "\n")
    temporary.replace(path)


def validate(params):
    thrusters = params["thrusters"]
    if len(thrusters) != 6:
        raise ValueError("Six thrusters are required")
    for key in ("polarity", "water_scale", "reverse_scale"):
        if len(params["motor"][key]) != 6:
            raise ValueError(f"motor.{key} needs six values")
    if sorted(params["motor"]["pi_motor"]) != [1, 2, 3, 4, 5, 6]:
        raise ValueError("motor.pi_motor must use each Pi motor 1-6 exactly once")
    if any(not 0.2 <= v <= 3.0 for v in params["motor"]["reverse_scale"]):
        raise ValueError("motor.reverse_scale values must be 0.2-3.0")
    if any(p not in (1, -1) for p in params["motor"]["polarity"]):
        raise ValueError("motor.polarity values must be 1 or -1")
    for key in ("m_eff", "i_eff", "drag_lin", "drag_quad"):
        values = params["hydro"][key]
        if len(values) != 3 or any(v < 0 for v in values):
            raise ValueError(f"hydro.{key} needs three non-negative values")
    if not 1 <= params["control"]["max_active_thrusters"] <= 6:
        raise ValueError("control.max_active_thrusters must be 1-6")
    if not 10 <= params["motor"]["max_percent"] <= 100:
        raise ValueError("motor.max_percent must be 10-100")
    caps = params["motor"].get("thruster_max_percent")
    if caps is not None and (len(caps) != 6 or any(c is not None and not 10 <= c <= 100 for c in caps)):
        raise ValueError("motor.thruster_max_percent needs six values, each 10-100 or null")
    if sorted(params["sonar"]["esp32_sensor"]) != [1, 2, 3]:
        raise ValueError("sonar.esp32_sensor must use each ESP32 sensor 1-3 exactly once")
    if params["hydro"]["mass_kg"] <= 0:
        raise ValueError("hydro.mass_kg must be positive")


def require_verified(params, sections=("imu", "sonar", "motor", "hydro")):
    missing = [name for name in sections if not params[name].get("verified")]
    if not params["motor"].get("map_verified"):
        missing.append("motor map (run identify_motors.py)")
    if missing:
        raise RuntimeError("Calibration not verified: " + ", ".join(missing))
