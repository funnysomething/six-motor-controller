"""Fits for the in-water calibration dive.

Thrust comes from the thrust map, so every fitted mass, drag and buoyancy is in
the thrust map's units. If the thrust map is 20% strong, the fitted values are
20% strong too, and the controller stays consistent: it asks for force through
the same map. The vehicle mass only enters through the buoyancy force times
the centre of buoyancy offset, and the hover fit measures that product.
"""

import math

import numpy as np

from ..mathutil import GRAVITY


def _levenberg_marquardt(residual, x0, iterations=40):
    x = np.asarray(x0, dtype=float)
    r = residual(x)
    cost = r @ r
    damping = 1e-3
    for _ in range(iterations):
        J = np.empty((len(r), len(x)))
        for j in range(len(x)):
            step = 1e-6 * max(1.0, abs(x[j]))
            probe = x.copy()
            probe[j] += step
            J[:, j] = (residual(probe) - r) / step
        A = J.T @ J
        g = J.T @ r
        improved = False
        for _ in range(10):
            dx = -np.linalg.solve(A + damping * np.diag(np.diag(A) + 1e-12), g)
            trial = residual(x + dx)
            if trial @ trial < cost:
                x, r, cost = x + dx, trial, trial @ trial
                damping = max(1e-9, damping / 3)
                improved = True
                break
            damping *= 4
        if not improved or np.linalg.norm(dx) < 1e-9:
            break
    return x, r


def lag(t, values, tau):
    """First-order thruster lag applied to commanded force or torque."""
    out = np.empty(len(values))
    state = values[0]
    for k in range(len(values)):
        if k:
            state += (values[k] - state) * min(1.0, (t[k] - t[k - 1]) / tau)
        out[k] = state
    return out


def fit_translation_axis(windows, d_quad, m_prior=4.0, d_lin_prior=2.0, tau=0.12):
    """Fit m v' = F - d_lin v - d_quad v|v| + b to sonar positions.

    windows: list of dicts with `t_force`, `force` (world force along the axis
    from the thrust map, piecewise constant) and `t_pos`, `pos` (sonar
    positions). Each window gets its own start position and velocity.
    Returns m_eff, d_lin, b and the RMS position error in metres.
    """
    windows = [dict(w, force=lag(w["t_force"], np.asarray(w["force"], float), tau))
               for w in windows if len(w["t_pos"]) >= 4]
    if not windows:
        raise ValueError("No usable step windows")

    def simulate(m, d_lin, b, p0, v0, window):
        t_force, force = np.asarray(window["t_force"]), np.asarray(window["force"])
        t0, t_end = window["t_pos"][0], window["t_pos"][-1]
        dt = 0.005
        times = np.arange(t0, t_end + dt, dt)
        p, v = p0, v0
        out = np.empty(len(times))
        for k, t in enumerate(times):
            out[k] = p
            index = max(0, np.searchsorted(t_force, t, side="right") - 1)
            accel = (force[index] - d_lin * v - d_quad * v * abs(v) + b) / m
            v += accel * dt
            p += v * dt
        return np.interp(window["t_pos"], times, out)

    def residual(x):
        m, d_lin, b = math.exp(x[0]), abs(x[1]), x[2]
        parts = []
        for i, window in enumerate(windows):
            p0, v0 = x[3 + 2 * i], x[4 + 2 * i]
            parts.append(simulate(m, d_lin, b, p0, v0, window) - np.asarray(window["pos"]))
        return np.concatenate(parts)

    x0 = [math.log(m_prior), d_lin_prior, 0.0]
    for window in windows:
        x0 += [window["pos"][0], 0.0]
    x, r = _levenberg_marquardt(residual, x0)
    return dict(m_eff=math.exp(x[0]), d_lin=abs(x[1]), b=float(x[2]),
                rms_m=float(np.sqrt(np.mean(r * r))))


def fit_rotation_axis(segments, c_quad, tau=0.12):
    """Fit I r' = N - c_lin r - c_quad r|r| by integral regression on gyro rate.

    segments: list of (t, rate, torque) arrays with uniform-ish sampling.
    Returns i_eff, c_lin and the RMS rate error.
    """
    rows, rhs = [], []
    for t, rate, torque in segments:
        t, rate, torque = map(np.asarray, (t, rate, torque))
        torque = lag(t, torque.astype(float), tau)
        dt = np.diff(t)
        integral_torque = np.concatenate([[0], np.cumsum(0.5 * (torque[1:] + torque[:-1]) * dt)])
        integral_rate = np.concatenate([[0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * dt)])
        quad = rate * np.abs(rate)
        integral_quad = np.concatenate([[0], np.cumsum(0.5 * (quad[1:] + quad[:-1]) * dt)])
        # I (r - r0) = int N - c_lin int r - c_quad int r|r|
        rows.append(np.column_stack([rate - rate[0], integral_rate]))
        rhs.append(integral_torque - c_quad * integral_quad)
    A, y = np.vstack(rows), np.concatenate(rhs)
    (inertia, c_lin), *_ = np.linalg.lstsq(A, y, rcond=None)
    rms = float(np.sqrt(np.mean((A @ [inertia, c_lin] - y) ** 2)))
    return dict(i_eff=float(inertia), c_lin=float(max(0.0, c_lin)), rms=rms)


def static_offsets(B_body, forces, q):
    """Steady thrust wrench at rest: it balances gravity and buoyancy exactly.

    Uses only the thrust map, so controller gains and integrator limits do
    not affect the result.
    """
    from ..mathutil import q_to_R
    wrench = np.asarray(B_body) @ np.asarray(forces)
    return q_to_R(q) @ wrench[:3], wrench[3:]


def hover_offsets(params, B_lever, forces, q):
    """Net buoyancy and horizontal centre of buoyancy offset from a level hover.

    Level and still: thrust force (world, Z down) equals the net buoyancy
    pushing down, and thrust moment (K, M) = (B r_y, -B r_x).
    """
    hydro = params["hydro"]
    buoyancy = hydro["mass_kg"] * GRAVITY + hydro["net_buoyancy_N"]
    force_w, moment = static_offsets(B_lever, forces, q)
    net_buoyancy = float(force_w[2])
    buoyancy = hydro["mass_kg"] * GRAVITY + net_buoyancy
    r_x = -moment[1] / buoyancy
    r_y = moment[0] / buoyancy
    return dict(net_buoyancy_N=net_buoyancy, r_cb_xy_m=[float(r_x), float(r_y)], moment=moment.tolist())


def reaction_torque(B_lever, forces, spins, prior):
    """k_q from the steady yaw moment the levers alone would leave, if measurable."""
    spin_force = float(np.dot(spins, np.asarray(forces)[2:5]))
    if abs(spin_force) < 1.0:
        return prior, False
    lever_yaw = float((np.asarray(B_lever) @ np.asarray(forces))[5])
    return lever_yaw / spin_force, True


def fit_centre_of_buoyancy(buoyancy_N, holds):
    """Centre of buoyancy offset from still holds at several attitudes.

    holds: list of (thrust moment in body axes, q). At rest the thrust moment
    cancels the buoyancy moment r x u, with u = R^T (-B e_z), so
    moment = u x r, which is linear in r.
    """
    from ..mathutil import E_Z, q_to_R
    rows, rhs = [], []
    for moment, q in holds:
        u = q_to_R(q).T @ (-E_Z * buoyancy_N)
        rows.append(np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]]))
        rhs.append(np.asarray(moment, dtype=float))
    A, y = np.vstack(rows), np.concatenate(rhs)
    r, *_ = np.linalg.lstsq(A, y, rcond=None)
    return r, float(np.sqrt(np.mean((A @ r - y) ** 2)))


def ballast_advice(net_buoyancy_N, r_cb_m, target=(0.4, 0.8), max_offset_m=0.005, buoyancy_N=31.4):
    """Plain advice for the operator. Returns (ok, lines)."""
    lines, ok = [], True
    low, high = target
    middle = (low + high) / 2
    grams = (net_buoyancy_N - middle) / GRAVITY * 1000
    if net_buoyancy_N < low or net_buoyancy_N > high:
        ok = False
        verb = "Add" if grams > 0 else "Remove"
        lines.append(f"Net buoyancy {net_buoyancy_N:+.2f} N is outside {low}-{high} N. "
                     f"{verb} about {abs(grams):.0f} g of ballast near the centre.")
    else:
        lines.append(f"Net buoyancy {net_buoyancy_N:+.2f} N is inside the {low}-{high} N target.")
    for axis, (name, positive, negative) in enumerate((("fore-aft", "bow", "stern"),
                                                       ("side", "starboard", "port"))):
        offset = r_cb_m[axis]
        if abs(offset) > max_offset_m:
            ok = False
            # Weight moved toward the side the buoyancy centre leans to brings it back over the CG.
            gram_cm = buoyancy_N / GRAVITY * 1000 * abs(offset) * 100
            side = positive if offset > 0 else negative
            lines.append(f"Centre of buoyancy is {offset * 1000:+.1f} mm off {name}. "
                         f"Move about {gram_cm:.0f} g*cm of ballast toward the {side} "
                         f"(for example {gram_cm / 10:.0f} g at 10 cm).")
    if r_cb_m[2] > -0.005:
        ok = False
        lines.append(f"Centre of buoyancy is only {-r_cb_m[2] * 1000:.1f} mm above the centre of "
                     "gravity. Move weight lower or flotation higher for passive stability.")
    return ok, lines


def wall_square(yaws, valid, spacing_rad=0.0):
    """Heading zero and beam half-angle from a slow yaw sweep in front of a wall.

    A flat wall echoes only while the beam is within its half-angle of the
    wall normal, so the middle of the echo window is the square heading.
    """
    yaws = np.asarray(yaws, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if valid.sum() < 3:
        raise ValueError("The front sonar never saw the wall during the sweep")
    seen = yaws[valid]
    low, high = seen.min(), seen.max()
    if low <= yaws.min() + 1e-3 or high >= yaws.max() - 1e-3:
        raise ValueError("The echo window reached the end of the sweep; sweep wider")
    # The first and last echoes sit up to one sample spacing inside the true edges.
    return dict(heading_zero_rad=float((low + high) / 2),
                valid_beam_deg=float(math.degrees(high - low + spacing_rad) / 2))


def reversal_response(t, yaw_rate, forward_at, reverse_at, spin_up_s=0.6):
    """Time from the reverse command until the yaw acceleration has clearly flipped.

    The reference is the peak acceleration while the thruster spun up forward;
    rate damping brings the acceleration near zero before the reversal.
    """
    t, yaw_rate = np.asarray(t), np.asarray(yaw_rate)
    accel = np.convolve(np.gradient(yaw_rate, t), np.ones(5) / 5, mode="same")
    spin_up = accel[(t >= forward_at) & (t <= forward_at + spin_up_s)]
    if not len(spin_up):
        return None
    reference = spin_up[np.argmax(np.abs(spin_up))]
    # Damping already decelerates the vehicle during the coast. Measure the
    # change from the coast's last acceleration, not the sign of the acceleration.
    coast = accel[(t > reverse_at - 0.1) & (t <= reverse_at)]
    base = coast.mean() if len(coast) else 0.0
    after = (t > reverse_at) & (-np.sign(reference) * (accel - base) > 0.3 * abs(reference))
    if not after.any():
        return None
    return float(t[np.argmax(after)] - reverse_at)
