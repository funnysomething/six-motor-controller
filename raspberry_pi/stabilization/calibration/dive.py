"""Autonomous calibration dive (design section 4.3). Runs once per vehicle build.

It uses the normal run sequence to arm, calibrate gyro bias at the surface and
descend, then replaces the plain hold with a list of tests. When it finishes,
`result` holds the fitted values, an updated parameter set and a report. The
caller saves the parameters to a new file after reviewing the report.
"""

import copy
import math

import numpy as np

from ..estimation import SONAR_DOWN, SONAR_FRONT, SONAR_LEFT
from ..allocation import thruster_matrix
from ..mathutil import q_to_R
from ..params import ballast_target
from ..supervisor import DONE, RunPlan, Supervisor
from . import fit

AXIS_SONAR = {0: SONAR_FRONT, 1: SONAR_LEFT, 2: SONAR_DOWN}


def build_phases(pulse_N=0.3, yaw_torque=0.03, tilt_deg=5.0, sweep_deg=40.0, sweep_rate_deg=2.0,
                 reversal_coasts=(0.5, 0.3, 0.2, 0.1)):
    """(name, seconds, settings) in order. Settings drive `CalibrationDive.hold_step`."""
    phases = [("settle", 10.0, {}), ("hover", 20.0, {})]
    tilt = math.radians(tilt_deg)
    for name, roll, pitch in (("pitch+", 0, tilt), ("pitch-", 0, -tilt),
                              ("roll+", tilt, 0), ("roll-", -tilt, 0)):
        phases.append((name, 12.0, dict(roll=roll, pitch=pitch)))
    phases.append(("level", 8.0, {}))
    for k in range(4):
        sign = 1 if k % 2 == 0 else -1
        phases.append((f"yaw{k}", 3.0, dict(free_yaw=True, wrench=[0, 0, 0, 0, 0, sign * yaw_torque])))
    phases.append(("yaw-recover", 10.0, dict(recapture_yaw=False)))
    for axis in range(3):
        for repeat in range(2):
            push = np.zeros(6)
            push[axis] = pulse_N
            phases.append((f"step{axis}.{repeat}+", 2.0, dict(free_axis=axis, wrench=push.tolist(), window=axis)))
            phases.append((f"step{axis}.{repeat}-", 2.0, dict(free_axis=axis, wrench=(-push).tolist(), window=axis)))
            phases.append((f"step{axis}.{repeat}=", 8.0, {}))
    sweep = math.radians(sweep_deg)
    rate = math.radians(sweep_rate_deg)
    # Each leg stops 3 degrees after the echo disappears, so the left and front
    # beams spend as little time off their walls as possible. The leg lengths
    # are the limits if the echo never disappears.
    phases.append(("sweep-out", sweep / rate, dict(yaw_rate=rate, sweep=1, limit=sweep)))
    phases.append(("sweep-back", 2 * sweep / rate, dict(yaw_rate=-rate, sweep=-1, limit=sweep)))
    phases.append(("sweep-home", sweep / rate, dict(yaw_rate=rate, sweep=0, limit=sweep)))
    phases.append(("sweep-settle", 8.0, {}))
    for coast in reversal_coasts:
        phases.append((f"rev{coast}", 1.5 + coast + 1.5, dict(reversal=coast, free_yaw=True)))
        phases.append((f"rev{coast}=", 8.0, {}))
    return phases


class CalibrationDive(Supervisor):
    def __init__(self, stabilizer, plan=None, phases=None, reversal_percent=50.0):
        super().__init__(stabilizer, plan or RunPlan(hold_height_m=0.45))
        self.phases = phases or build_phases()
        self.reversal_percent = reversal_percent
        self.phase = -1
        self.phase_start = None
        self.home = None
        self.samples = []
        self.sonar_samples = []
        self.result = None
        self.last_echo_offset = None
        self.echo_now = False
        stabilizer.sonar_listener = self._on_sonar

    # Recording ----------------------------------------------------------

    def _on_sonar(self, sensor, range_m, age_s):
        if sensor == SONAR_FRONT and self.home is not None:
            self.echo_now = range_m is not None
            if self.echo_now:
                self.last_echo_offset = self.stab.target.yaw - self.home[1]
        if self.phase >= 0:
            self.sonar_samples.append((self.stab.last_imu or 0.0, self.phase, sensor, range_m,
                                       self.stab.attitude.q.copy()))

    def _record(self, now):
        stab = self.stab
        self.samples.append(dict(
            t=now, phase=self.phase, q=stab.attitude.q.copy(), yaw=stab.attitude.yaw,
            rate=(stab.gyro - stab.attitude.bias).copy(), forces=stab.applied_forces.copy(),
            integral=stab.integral.copy(), disturbance=stab.position.disturbance.copy()))

    # Test driver --------------------------------------------------------

    def hold_step(self, now, elapsed):
        stab = self.stab
        if self.phase < 0:
            self.home = (stab.target.position.copy(), stab.target.yaw)
            self._start_phase(0, now)
        name, seconds, settings = self.phases[self.phase]
        if now - self.phase_start >= seconds or self._sweep_leg_done(settings):
            if self.phase + 1 >= len(self.phases):
                self._enter(DONE, now, "calibration dive complete")
                self.result = self.analyze()
                return None
            self._start_phase(self.phase + 1, now)
            name, seconds, settings = self.phases[self.phase]
        if "yaw_rate" in settings:
            stab.target.yaw += settings["yaw_rate"] * 0.02
            if settings.get("sweep") == 0:
                stab.target.yaw = min(stab.target.yaw, self.home[1])
        self._record(now)
        return settings.get("wrench")

    def _sweep_leg_done(self, settings):
        if "sweep" not in settings:
            return False
        offset = self.stab.target.yaw - self.home[1]
        direction = settings["sweep"]
        if direction == 0:
            return offset >= 0
        if self.echo_now or self.last_echo_offset is None:
            return False
        margin = math.radians(3)
        return direction * (offset - self.last_echo_offset) >= margin and direction * self.last_echo_offset > 0

    def _start_phase(self, index, now):
        stab = self.stab
        self.phase, self.phase_start = index, now
        _, _, settings = self.phases[index]
        position, yaw = self.home
        stab.healthy[:] = True
        stab.target.position = position.copy()
        stab.target.roll = settings.get("roll", 0.0)
        stab.target.pitch = settings.get("pitch", 0.0)
        stab.target.hold_yaw = not settings.get("free_yaw", False)
        if not settings.get("sweep"):
            stab.target.yaw = yaw
        axes = [True, True, True]
        if "free_axis" in settings:
            axes[settings["free_axis"]] = False
        if "reversal" in settings:
            axes[0] = False
            stab.healthy[0] = False
        stab.target.position_axes = tuple(axes)

    def reversal_coast(self):
        """The coast under test while T1's reversal test runs, else None."""
        if self.mode != "HOLD" or self.phase < 0:
            return None
        return self.phases[self.phase][2].get("reversal")

    def override_outputs(self, now, percents):
        if self.phase < 0:
            return percents
        _, _, settings = self.phases[self.phase]
        if "reversal" not in settings:
            return percents
        # T1 runs open loop: forward, a coast of the length under test, then reverse.
        # The runtime must apply this coast instead of the usual 0.5 s pause.
        t = now - self.phase_start
        coast = settings["reversal"]
        power = min(self.reversal_percent, self.stab.params["motor"]["max_percent"])
        pct = power if t < 1.5 else (0.0 if t < 1.5 + coast else -power)
        percents = list(percents)
        percents[0] = pct
        self.stab.applied_forces[0] = self.stab.maps[0].to_force(pct)
        return percents

    # Analysis -----------------------------------------------------------

    def _phase_samples(self, prefix):
        indices = [i for i, (name, _, _) in enumerate(self.phases) if name.startswith(prefix)]
        return [s for s in self.samples if s["phase"] in indices]

    def _steady(self, name, key, last_s=4.0):
        rows = self._phase_samples(name)
        end = rows[-1]["t"]
        return np.mean([r[key] for r in rows if r["t"] >= end - last_s], axis=0)

    def _translation_windows(self, axis):
        stab = self.stab
        cfg = stab.params["sonar"]
        sensor = AXIS_SONAR[axis]
        windows = []
        for repeat in range(2):
            names = (f"step{axis}.{repeat}+", f"step{axis}.{repeat}-")
            indices = [i for i, (n, _, _) in enumerate(self.phases) if n in names]
            rows = [s for s in self.samples if s["phase"] in indices]
            if not rows:
                continue
            t_force = [r["t"] for r in rows]
            force = [(q_to_R(r["q"]) @ (stab.B[:3] @ r["forces"]))[axis] for r in rows]
            t_pos, pos = [], []
            for t, phase, s, range_m, q in self.sonar_samples:
                if s != sensor or phase not in indices or range_m is None:
                    continue
                if not stab.position.beam_valid(sensor, q, cfg["axes"][sensor]):
                    continue
                normal = np.zeros(3)
                normal[axis] = [1, -1, 1][axis]
                offset = q_to_R(q) @ np.asarray(cfg["positions_m"][sensor])
                t_pos.append(t - 0.06)
                pos.append(-(range_m + normal @ offset) / normal[axis])
            windows.append(dict(t_force=t_force, force=force, t_pos=t_pos, pos=pos))
        return windows

    def analyze(self):
        stab, params = self.stab, self.stab.params
        hydro = params["hydro"]
        new = copy.deepcopy(params)
        report, fits = [], {}

        for axis, name in enumerate(("surge", "sway", "heave")):
            try:
                result = fit.fit_translation_axis(self._translation_windows(axis), hydro["drag_quad"][axis],
                                                  hydro["m_eff"][axis], hydro["drag_lin"][axis],
                                                  params["motor"]["tau_s"])
            except ValueError as error:
                report.append(f"{name}: no fit ({error})")
                continue
            fits[name] = result
            new["hydro"]["m_eff"][axis] = result["m_eff"]
            new["hydro"]["drag_lin"][axis] = result["d_lin"]
            report.append(f"{name}: effective mass {result['m_eff']:.2f} kg, linear drag "
                          f"{result['d_lin']:.2f} N/(m/s), position RMS {result['rms_m'] * 100:.1f} cm")

        rows = self._phase_samples("yaw")
        rows = [r for r in rows if not self.phases[r["phase"]][0].startswith("yaw-recover")]
        if rows:
            segments = []
            for phase in sorted({r["phase"] for r in rows}):
                seg = [r for r in rows if r["phase"] == phase]
                segments.append((np.array([r["t"] for r in seg]), np.array([r["rate"][2] for r in seg]),
                                 np.array([stab.B[5] @ r["forces"] for r in seg])))
            result = fit.fit_rotation_axis(segments, hydro["ang_drag_quad"][2], params["motor"]["tau_s"])
            fits["yaw"] = result
            new["hydro"]["i_eff"][2] = result["i_eff"]
            new["hydro"]["ang_drag_lin"][2] = result["c_lin"]
            report.append(f"yaw: effective inertia {result['i_eff']:.3f} kg m^2, drag {result['c_lin']:.3f} N m s")

        lever_params = copy.deepcopy(params)
        lever_params["hydro"]["k_q_Nm_per_N"] = 0.0
        B_lever = thruster_matrix(lever_params)
        hover_forces, hover_q = self._steady("hover", "forces"), self._steady("hover", "q")
        hover = fit.hover_offsets(params, B_lever, hover_forces, hover_q)
        buoyancy_N = hydro["mass_kg"] * 9.80665 + hover["net_buoyancy_N"]
        holds = []
        for name in ("hover", "pitch+", "pitch-", "roll+", "roll-"):
            forces, q = self._steady(name, "forces"), self._steady(name, "q")
            holds.append(((B_lever @ forces)[3:], q / np.linalg.norm(q)))
        r_cb, cb_rms = fit.fit_centre_of_buoyancy(buoyancy_N, holds)
        r_cb = r_cb.tolist()
        spins = [t["spin"] for t in params["thrusters"][2:5]]
        k_q, measured = fit.reaction_torque(B_lever, hover_forces, spins, hydro["k_q_Nm_per_N"])
        new["hydro"]["net_buoyancy_N"] = hover["net_buoyancy_N"]
        new["hydro"]["r_cb_m"] = r_cb
        new["hydro"]["k_q_Nm_per_N"] = k_q
        fits["hover"] = dict(hover, r_cb_m=r_cb, cb_rms_Nm=cb_rms, k_q=k_q, k_q_measured=measured)
        report.append(f"net buoyancy {hover['net_buoyancy_N']:+.2f} N (positive floats)")
        report.append(f"centre of buoyancy relative to the centre of gravity: "
                      f"{', '.join(f'{v * 1000:+.1f}' for v in r_cb)} mm (x, y, z)")
        report.append(f"propeller reaction torque: {k_q * 1000:.2f} mN m per N"
                      + ("" if measured else " (too little vertical thrust to measure; kept the estimate)"))

        sweep = [s for s in self.sonar_samples
                 if s[2] == SONAR_FRONT and self.phases[s[1]][0].startswith("sweep-") and s[1] is not None
                 and self.phases[s[1]][0] != "sweep-settle"]
        if sweep:
            from ..mathutil import q_to_euler
            try:
                # One front sample every 0.3 s at the sweep rate.
                rate = abs(self.phases[[n for n, _, _ in self.phases].index("sweep-out")][2]["yaw_rate"])
                result = fit.wall_square([q_to_euler(s[4])[2] for s in sweep],
                                         [s[3] is not None for s in sweep], spacing_rad=rate * 0.3)
                fits["sweep"] = result
                new["sonar"]["valid_beam_deg"] = result["valid_beam_deg"]
                new["sonar"]["heading_zero_rad"] = result["heading_zero_rad"]
                report.append(f"front sonar echo half-angle {result['valid_beam_deg']:.1f} deg, "
                              f"wall-square heading {math.degrees(result['heading_zero_rad']):+.1f} deg")
            except ValueError as error:
                report.append(f"sweep: {error}")

        reversals = {}
        for i, (name, _, settings) in enumerate(self.phases):
            if "reversal" in settings:
                rows = [s for s in self.samples if s["phase"] == i]
                if rows:
                    t0 = rows[0]["t"]
                    reverse_at = t0 + 1.5 + settings["reversal"]
                    reversals[settings["reversal"]] = fit.reversal_response(
                        [r["t"] for r in rows], [r["rate"][2] for r in rows], t0, reverse_at)
        new["motor"]["measured_reversal_s"] = {str(k): v for k, v in reversals.items()}
        if reversals:
            report.append("reversal response after coast: " + ", ".join(
                f"{k:.1f} s -> {'none' if v is None else f'{v:.2f} s'}" for k, v in reversals.items())
                + ". The controller keeps the 0.5 s pause.")

        hover = self._phase_samples("hover")
        if hover:
            # PWM the vertical thrusters need just to float level in place. Above
            # 80% of the motor limit, little is left for heave and disturbances.
            limit = params["motor"]["max_percent"]
            vertical = [i for i, t in enumerate(params["thrusters"]) if abs(np.asarray(t["axis"])[2]) > 0.5]
            mean_forces = np.mean([r["forces"] for r in hover], axis=0)
            peak = max(abs(stab.maps[i].to_percent(mean_forces[i])) for i in vertical)
            line = f"holding level takes {peak:.0f}% PWM on the busiest vertical thruster, of a {limit:.0f}% limit"
            if peak > 0.8 * limit:
                line += ("; little is left for descent and disturbances. Lower the net buoyancy toward "
                         "the bottom of its target, or raise motor.max_percent")
            report.append(line + ".")

        target, max_offset = ballast_target(params)
        ok, advice = fit.ballast_advice(new["hydro"]["net_buoyancy_N"], r_cb, target,
                                        max_offset_m=max_offset, buoyancy_N=buoyancy_N)
        report.extend(advice)
        translation_ok = all(name in fits and fits[name]["rms_m"] < 0.02 for name in ("surge", "sway", "heave"))
        new["hydro"]["verified"] = bool(ok and translation_ok and "yaw" in fits)
        new["sonar"]["verified"] = "sweep" in fits
        # With no bench rig the default thrust curve stays, and the dive fits
        # mass and drag in its units (design section 4.2). A verified dive
        # therefore verifies the motor section too.
        new["motor"]["verified"] = new["hydro"]["verified"]
        if not new["hydro"]["verified"]:
            report.append("hydro not verified: fix the items above and run the dive again.")
        return dict(fits=fits, params=new, report=report, ballast_ok=ok)
