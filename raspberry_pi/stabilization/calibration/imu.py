"""IMU calibration fits and the correction applied to every raw sample.

Raw samples are in sensor axes: gyro rad/s, accelerometer g, compass any unit.
Corrections run in sensor axes first, then rotate into body axes.
"""

import math

import numpy as np


class ImuCorrection:
    def __init__(self, imu_params):
        # One rotation per chip: the SEN0140's chips need not share axis directions.
        self.R = np.asarray(imu_params["body_rotation"], dtype=float)
        self.R_gyro = np.asarray(imu_params.get("gyro_rotation") or imu_params["body_rotation"], dtype=float)
        self.R_mag = np.asarray(imu_params.get("mag_rotation") or imu_params["body_rotation"], dtype=float)
        self.gyro_bias = np.asarray(imu_params["gyro_bias_rad_s"], dtype=float)
        self.accel_bias = np.asarray(imu_params["accel_bias_g"], dtype=float)
        self.accel_scale = np.asarray(imu_params["accel_scale"], dtype=float)
        self.mag_hard = np.asarray(imu_params["mag_hard"], dtype=float)
        self.mag_soft = np.asarray(imu_params["mag_soft"], dtype=float)
        self.mag_motor = np.asarray(imu_params["mag_motor_comp"], dtype=float)

    def gyro(self, raw):
        return self.R_gyro @ (np.asarray(raw, dtype=float) - self.gyro_bias)

    def accel(self, raw):
        return self.R @ ((np.asarray(raw, dtype=float) - self.accel_bias) / self.accel_scale)

    def mag(self, raw, motor_percents=None):
        """Field in body axes, strength 1, with thruster interference removed."""
        field = self.R_mag @ (self.mag_soft @ (np.asarray(raw, dtype=float) - self.mag_hard))
        if motor_percents is not None:
            field = field - self.mag_motor @ (np.asarray(motor_percents, dtype=float) / 100.0)
        return field


def fit_gyro_bias(samples):
    samples = np.asarray(samples, dtype=float)
    if len(samples) < 100:
        raise ValueError("Need at least 100 still gyro samples (1 s at 100 Hz)")
    return samples.mean(axis=0), samples.std(axis=0)


def fit_accel_six_face(faces):
    """faces: six arrays of still samples, one per face. Returns bias, scale, worst norm error."""
    means = np.array([np.asarray(face, dtype=float).mean(axis=0) for face in faces])
    if len(means) != 6:
        raise ValueError("Need six faces")
    bias, scale = np.zeros(3), np.ones(3)
    for axis in range(3):
        high = means[np.argmax(means[:, axis]), axis]
        low = means[np.argmin(means[:, axis]), axis]
        if high < 0.7 or low > -0.7:
            raise ValueError(f"Axis {axis}: no face points it up and down")
        bias[axis] = (high + low) / 2
        scale[axis] = (high - low) / 2
    corrected = (means - bias) / scale
    return bias, scale, float(np.abs(np.linalg.norm(corrected, axis=1) - 1).max())


def fit_accel_poses(pose_means):
    """Bias and scale from still poses at any orientations. Returns bias, scale, worst norm error.

    Fits a x^2 + b y^2 + c z^2 + d x + e y + f z = 1, an ellipsoid along the
    sensor axes, through the mean of each pose. Unlike the six-face fit, the
    poses need not line up with gravity, so a vehicle held by hand works.
    Each axis still has to point roughly up in one pose and down in another.
    """
    m = np.asarray(pose_means, dtype=float)
    if len(m) < 6:
        raise ValueError("Need at least six poses")
    for axis in range(3):
        if m[:, axis].max() < 0.5 or m[:, axis].min() > -0.5:
            raise ValueError(f"Axis {axis}: no pose points it up and down")
    x, y, z = m.T
    D = np.column_stack([x * x, y * y, z * z, x, y, z])
    a, b, c, d, e, f = np.linalg.lstsq(D, np.ones(len(m)), rcond=None)[0]
    quad = np.array([a, b, c])
    if np.any(quad <= 0):
        raise ValueError("Poses do not describe an ellipsoid; spread them over all six directions")
    lin = np.array([d, e, f])
    bias = -lin / (2 * quad)
    gain = 1 + np.sum(lin * lin / (4 * quad))
    scale = np.sqrt(gain / quad)
    corrected = (m - bias) / scale
    return bias, scale, float(np.abs(np.linalg.norm(corrected, axis=1) - 1).max())


def fit_body_rotation(level_accel, nose_up_accel):
    """Sensor-to-body rotation from two still poses: level, then nose pointing up.

    Level reads (0, 0, -1) g in body axes and nose up reads (1, 0, 0) g.
    """
    z_body = -np.asarray(level_accel, dtype=float)
    z_body /= np.linalg.norm(z_body)
    x_body = np.asarray(nose_up_accel, dtype=float)
    x_body = x_body - z_body * (x_body @ z_body)
    x_body /= np.linalg.norm(x_body)
    y_body = np.cross(z_body, x_body)
    return np.array([x_body, y_body, z_body])


def fit_mag_ellipsoid(samples):
    """Hard and soft iron fit. Returns hard offset, soft matrix and residual RMS.

    Solves a x^2 + b y^2 + c z^2 + 2d xy + 2e xz + 2f yz + 2g x + 2h y + 2i z = 1.
    The soft matrix maps the field to a unit sphere.
    """
    m = np.asarray(samples, dtype=float)
    if len(m) < 50:
        raise ValueError("Need at least 50 compass samples over varied orientations")
    x, y, z = m.T
    D = np.column_stack([x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z, 2 * x, 2 * y, 2 * z])
    coeffs, *_ = np.linalg.lstsq(D, np.ones(len(m)), rcond=None)
    a, b, c, d, e, f, g, h, i = coeffs
    M = np.array([[a, d, e], [d, b, f], [e, f, c]])
    center = -np.linalg.solve(M, [g, h, i])
    k = 1 + center @ M @ center
    values, vectors = np.linalg.eigh(M / k)
    if np.any(values <= 0):
        raise ValueError("Compass samples do not describe an ellipsoid; rotate through more orientations")
    soft = vectors @ np.diag(np.sqrt(values)) @ vectors.T
    corrected = (soft @ (m - center).T).T
    residual = float(np.sqrt(np.mean((np.linalg.norm(corrected, axis=1) - 1) ** 2)))
    return center, soft, residual


def fit_motor_interference(fields, percents, still_field):
    """Linear compass offset per unit thruster command, from the interference test.

    fields: corrected body-axis fields while thrusters run; percents: the six
    commands for each sample; still_field: the field with thrusters off. The
    vehicle must not rotate during the test.
    """
    U = np.asarray(percents, dtype=float) / 100.0
    delta = np.asarray(fields, dtype=float) - np.asarray(still_field, dtype=float)
    K, *_ = np.linalg.lstsq(U, delta, rcond=None)
    return K.T  # 3 x 6


def heading_error_deg(field, reference):
    """Heading difference between two level body-axis fields."""
    a = math.atan2(field[1], field[0])
    b = math.atan2(reference[1], reference[0])
    return abs(math.degrees((a - b + math.pi) % (2 * math.pi) - math.pi))
