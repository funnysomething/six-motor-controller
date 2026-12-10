"""Control process for one run: hold a spot, or the once-per-build calibration dive.

    python3 -m raspberry_pi.stabilization.runtime.controlsd --params vehicle.json --log run.jsonl
    nc <pi-address> 5005        then type: arm

Rates: IMU 100 Hz, control and ESP32 transaction 50 Hz, compass 10 Hz,
enclosure pressure 1 Hz. Exits with thrusters stopped. If the ESP32 never
acknowledges the stop, the DIR lines stay put for 1.1 s so the ESP32's own
1 s watchdog disables PWM first.
"""

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import threading
import time

import numpy as np

from .. import params as P
from ..sequence import Sequence, load_sequence, total_seconds
from ..hoop_mission import HoopMission, HoopPlan
from ..hoop_to_statue import HoopThenStatue, ReturnPlan, statue_plan_after_hoop
from ..statue_approach import ApproachPlan, BenchGyro, StatueApproach
from ..tank_edges import EDGE_MAX_FORCE_N, EDGE_SPEED, FEET, LEGS, TankEdges
from ..allocation import to_pi_order
from ..calibration.dive import CalibrationDive
from ..calibration.imu import ImuCorrection
from ..control import Stabilizer
from ..estimation import SONAR_DOWN
from ..supervisor import (ABORT, DISARMED, DONE, BenchTest, Health, HeightHold, ImuHeightHold, RunPlan,
                          ManualRun, SonarImuHeightHold, Supervisor, TiltHold)
from . import tilt_view
from .command_server import CommandServer

IMU_PERIOD = 0.01
CONTROL_PERIOD = 0.02
MAG_EVERY = 10  # IMU reads
PRESSURE_PERIOD = 1.0
LINK_FAULT_MISSES = 10  # 200 ms without an acknowledgement
SONAR_FRESH_S = 1.0


class Runtime:
    """The control loop, independent of real hardware so tests can drive it."""

    def __init__(self, params, imu, output, mission, clock=time.monotonic, sleep=time.sleep, log=None,
                 phase_file=None):
        self.params = params
        self.phase_file, self.phase_text = phase_file, None  # the phase drawn on the camera video
        self.imu = imu
        self.output = output
        self.mission = mission
        self.stab = mission.stab
        self.correct = ImuCorrection(params["imu"])
        self.clock, self.sleep = clock, sleep
        self.log = log
        self.imu_reads = 0
        self.last_imu_at = None
        self.imu_errors = 0
        self.pressure_baseline = None
        self.pressure = None
        self.next_pressure = 0.0
        self.last_gyro = self.last_accel = None
        self.live_print_every = None  # seconds between live lines, None for none
        self.next_live_print = 0.0
        self.last_valid_sonar = [None] * 3  # (measured_at, range_m), front, left, down
        # ESP32 sensor index (0-2) to role: 0 front, 1 left, 2 down.
        self.sonar_role = {number - 1: role for role, number in enumerate(params["sonar"]["esp32_sensor"])}
        self.overruns_in_row = 0
        self.overruns_total = 0
        self.last_sent = [0] * 6
        self.last_mode = None
        self.stop_requested = False
        self.exit_on_done = isinstance(mission, CalibrationDive) or getattr(mission, "exit_on_done", False)
        self.next_flush = 0.0
        self.lock = threading.Lock()
        self.snapshot = {}

    # Inputs -----------------------------------------------------------------

    def step_imu(self, now):
        try:
            gyro, accel = self.imu.read_motion()
        except OSError:
            self.imu_errors += 1
            return
        gyro_b, accel_b = self.correct.gyro(gyro), self.correct.accel(accel)
        mag_b = None
        self.imu_reads += 1
        if self.params["imu"]["mag_trusted"] and self.imu_reads % MAG_EVERY == 0:
            raw = self.imu.read_mag()
            if raw is not None:
                mag_b = self.correct.mag(raw, self._thruster_percents())
        self.stab.imu(now, gyro_b, accel_b, mag_b)
        self.last_gyro, self.last_accel = gyro_b, accel_b
        self.mission.record_imu(gyro_b, accel_b)
        self.last_imu_at = now

    def _thruster_percents(self):
        """Last sent Pi-order percents back in thruster order, for compass interference."""
        return [self.last_sent[m - 1] for m in self.params["motor"]["pi_motor"]]

    def _sonar(self, now, samples):
        for esp32_sensor, range_m, age in samples or ():
            sensor = self.sonar_role[esp32_sensor]
            self.stab.sonar(sensor, range_m, age)
            if range_m is not None:
                self.last_valid_sonar[sensor] = (now - age, range_m)

    def _health(self, now):
        ages, ranges = [], []
        for sample in self.last_valid_sonar:
            age = math.inf if sample is None else now - sample[0]
            ages.append(age)
            ranges.append(sample[1] if age < SONAR_FRESH_S else None)
        rise = 0.0
        if self.pressure is not None and self.pressure_baseline is not None:
            rise = self.pressure - self.pressure_baseline
        return Health(imu_age_s=math.inf if self.last_imu_at is None else now - self.last_imu_at,
                      link_ok=self.output.link.misses_in_row < LINK_FAULT_MISSES,
                      sonar_age_s=ages, sonar_range_m=ranges, overruns_in_row=self.overruns_in_row,
                      enclosure_pressure_rise_hPa=rise)

    # Control step -------------------------------------------------------------

    def handle_command(self, command, now):
        if command.startswith("set ") and hasattr(self.mission, "set_percent"):
            _, thruster, value = command.split()
            self.mission.set_percent(int(thruster), float(value))
            return
        if command.startswith("seconds ") and hasattr(self.mission, "run_seconds"):
            self.mission.run_seconds = float(command.split()[1])
            return
        if command.startswith("scale "):
            _, thruster, value = command.split()
            self.set_water_scale(int(thruster), float(value))
            return
        if command == "arm":
            self.pressure_baseline = self.pressure
            self.mission.arm(now)
        elif command in ("abort", "stop"):
            self.mission.abort(now, "operator " + command)
            self.stop_requested = command == "stop"

    def set_water_scale(self, thruster, value):
        """Change thruster T`thruster`'s thrust factor while running."""
        index = thruster - 1
        self.params["motor"]["water_scale"][index] = value
        self.stab.maps[index].water_scale = value
        self.stab._rebuild_allocator()
        print(f"T{thruster} thrust factor set to {value}", flush=True)

    def step_control(self, now):
        if now >= self.next_pressure:
            self.next_pressure = now + PRESSURE_PERIOD
            pressure = self.imu.read_pressure_hPa()
            if pressure is not None:
                self.pressure = pressure
        health = self._health(now)
        thruster_percents = self.mission.step(now, health)
        pi_percents = to_pi_order(thruster_percents, self.params)
        pause = None
        coast = getattr(self.mission, "reversal_coast", lambda: None)()
        if coast is not None:
            # The calibration dive's reversal test on T1 uses a shorter coast.
            pause = [self.output.pause] * 6
            pause[self.params["motor"]["pi_motor"][0] - 1] = coast
        samples, sent = self.output.apply(pi_percents, pause)
        self.last_sent = sent
        self.stab.report_sent(self._thruster_percents())
        self._sonar(now, samples)
        self._publish(now, health, thruster_percents, sent, samples)

    def _publish(self, now, health, thruster_percents, sent, samples):
        stab, mission = self.stab, self.mission
        roll, pitch, yaw = (math.degrees(v) for v in stab.attitude.euler)
        position = stab.position.position
        target = stab.target.position
        snapshot = dict(
            t=round(now, 3), mode=mission.mode, reason=mission.reason,
            rpy_deg=[round(roll, 2), round(pitch, 2), round(yaw, 2)],
            position_m=[round(v, 3) for v in position], position_fix=list(stab.position.initialized),
            target_m=None if target is None else [round(v, 3) for v in target],
            disturbance=[round(v, 4) for v in stab.position.disturbance],
            thrusters_pct=[round(v, 1) for v in thruster_percents], pi_sent_pct=list(sent),
            sonar_age_s=[None if math.isinf(a) else round(a, 2) for a in health.sonar_age_s],
            sonar_m=[None if r is None else round(r, 3) for r in health.sonar_range_m],  # front, left, down
            imu_age_ms=None if math.isinf(health.imu_age_s) else round(health.imu_age_s * 1000, 1),
            imu_errors=self.imu_errors, link_misses=self.output.link.misses_in_row,
            firmware_status=self.output.link.version, overruns=self.overruns_total,
            pressure_rise_hPa=round(health.enclosure_pressure_rise_hPa, 2))
        if self.phase_file is not None:
            text = mission.phase_text() if hasattr(mission, "phase_text") else mission.mode
            if text != self.phase_text:  # written only when it changes
                from .vision_link import write_phase
                write_phase(self.phase_file, text)
                self.phase_text = text
        info = getattr(mission, "last_info", None)
        snapshot.update(
            gyro_dps=None if self.last_gyro is None else [round(math.degrees(v), 2) for v in self.last_gyro],
            accel_g=None if self.last_accel is None else [round(float(v), 4) for v in self.last_accel],
            att_error_deg=None if info is None else [round(math.degrees(v), 2) for v in info.attitude_error],
            torque_Nm=[round(float(v), 4) for v in stab.last_torque],
            step=getattr(mission, "step_index", None),
            forces_N=(None if info is None or not (mission.mode in ("HOLD", "DESCEND")
                                                    or getattr(mission, "controlling", False))
                      else [round(float(v), 3) for v in info.forces]),
            thruster_sent_pct=self._thruster_percents(),
            dir_high=[int(bool(out.value)) for out in getattr(self.output, "outputs", ())] or None,
            pi_motor=list(self.params["motor"]["pi_motor"]),
            water_scale=list(self.params["motor"]["water_scale"]),
            max_percent=self.stab.params["motor"]["max_percent"],
            thruster_max_percent=P.thruster_caps(self.stab.params))
        if hasattr(mission, "setpoints"):
            snapshot.update(manual_pct=list(mission.setpoints), run_seconds=mission.run_seconds)
        if hasattr(mission, "log_fields"):
            snapshot.update(mission.log_fields())
        if self.live_print_every is not None and mission.mode == "HOLD" and now >= self.next_live_print:
            self.next_live_print = now + self.live_print_every
            print(tilt_view.line(snapshot, snapshot["pi_motor"]), flush=True)
        if isinstance(mission, SonarImuHeightHold):
            snapshot.update(
                height_stage=mission.stage,
                sonar_height_m=None if mission.sonar_height_m is None else round(mission.sonar_height_m, 3),
                sonar_accepted=mission.accepted,
                height_velocity_m_s=None if mission.velocity_m_s is None else round(mission.velocity_m_s, 3),
                accel_bias_m_s2=round(mission.bias_m_s2, 4), height_counts=dict(mission.counts))
        if isinstance(mission, HeightHold):
            snapshot.update(
                height_m=None if mission.height_m is None else round(mission.height_m, 3),
                height_target_m=None if mission.target_m is None else round(mission.target_m, 3),
                vertical_push_N=round(mission.push_N, 3), buoyancy_estimate_N=round(-mission.integral_N, 3),
                pid_N=None if mission.pid is None else [round(mission.pid.p, 3), round(mission.pid.integral, 3),
                                                        round(mission.pid.d, 3)])
        with self.lock:
            self.snapshot = snapshot
        tracker = getattr(getattr(self.output, "link", None), "sonar", None)
        raw_sonar = tracker.take_raw() if tracker is not None else None  # drained every step, logged or not
        if self.log is not None:
            record = dict(snapshot, sonar_new=[[self.sonar_role[s], r, round(a, 3)] for s, r, a in samples or ()])
            if tracker is not None:
                # Raw, by ESP32 sensor number, so the log can be read without
                # trusting sonar.esp32_sensor: [sensor 1-3, state, mm, age s, sequence].
                record["sonar_raw"] = raw_sonar
                record["sonar_counts"] = tracker.counts
            self.log.write(json.dumps(record) + "\n")
            if now >= self.next_flush:
                # Power can be cut at the end of a run in the water: lose at most 1 s.
                self.next_flush = now + 1.0
                self.log.flush()
        if mission.mode != self.last_mode:
            print(f"[{now:8.2f}] {mission.mode}" + (f": {mission.reason}" if mission.reason else ""), flush=True)
            self.last_mode = mission.mode

    def status(self):
        with self.lock:
            return dict(self.snapshot)

    # Loop -----------------------------------------------------------------------

    def run(self, commands=None, until=None):
        """Run until a stop command, or until `until` seconds on the clock."""
        next_imu = next_control = self.clock()
        while not self.stop_requested and (until is None or self.clock() < until):
            if self.exit_on_done and (self.mission.mode == DONE
                                      or (self.mission.mode == ABORT and getattr(self.mission, "exit_on_done", False))):
                break
            now = self.clock()
            if now >= next_imu:
                self.step_imu(now)
                next_imu += IMU_PERIOD
                if now - next_imu > 5 * IMU_PERIOD:
                    next_imu = now + IMU_PERIOD
            now = self.clock()
            if now >= next_control:
                late = now - next_control
                if late > CONTROL_PERIOD / 2:
                    self.overruns_in_row += 1
                    self.overruns_total += 1
                else:
                    self.overruns_in_row = 0
                for command in (commands() if commands else ()):
                    self.handle_command(command, now)
                self.step_control(now)
                next_control += CONTROL_PERIOD
                if now - next_control > 5 * CONTROL_PERIOD:
                    next_control = now + CONTROL_PERIOD
            wait = min(next_imu, next_control) - self.clock()
            if wait > 0:
                self.sleep(wait)


MAX_PUSH_DOWN_N = 1.0
# The four vertical thrusters give about 1.7 N together at the 50% limit;
# this leaves some for holding level.
MAX_PUSH_UP_N = 1.4


# For the IMU-only, tilt and height holds at the 50% motor cap. The
# full-power gains (3 rad/s) pinned the thrusters at the cap from a few
# degrees of tilt; 1.5 rad/s left them at 23-42% and too weak to level the
# vehicle in the 2026-12-04 tilt run. 2.5 rad/s gives about 70% of the
# full-power tilt gain.
GENTLE_ATTITUDE_BANDWIDTH = 2.5  # rad/s
# Tilt mode runs only the vertical thrusters, which needed more than 50% to
# level the vehicle by hand on 2026-12-04.
TILT_MAX_PERCENT = 80.0
# At 80% the gentle gains still asked for under 50%: the tilt error is
# clipped at max_tilt_rate / bandwidth, 12 deg at 2.5 rad/s. Tilt mode runs at
# the full-power bandwidth with a 19 deg clip, which reaches about 73% at
# 20-30 deg of tilt.
TILT_ATTITUDE_BANDWIDTH = 3.0  # rad/s
TILT_MAX_TILT_RATE = 1.0  # rad/s
GENTLE_INTEGRAL_LIMIT_NM = (0.15, 0.15, 0.03)


def build_mission(params, args):
    gentle = args.no_sonar or args.mode in ("height", "tilt", "edges", "statue", "hoop", "hoop-statue")
    bandwidth = getattr(args, "attitude_bandwidth", None)
    if bandwidth is None and gentle:
        bandwidth = TILT_ATTITUDE_BANDWIDTH if args.mode == "tilt" else GENTLE_ATTITUDE_BANDWIDTH
    if bandwidth is not None or args.mode == "tilt":
        params = copy.deepcopy(params)
    if bandwidth is not None:
        params["control"]["attitude_bandwidth_rad_s"] = bandwidth
    if args.mode == "tilt":
        params["control"]["max_tilt_rate_rad_s"] = TILT_MAX_TILT_RATE
    stab = Stabilizer(params)
    if gentle:
        stab.integral_limit_Nm = np.array(GENTLE_INTEGRAL_LIMIT_NM)
    plan = RunPlan(hold_height_m=0.40 if args.hold_height is None else args.hold_height,
                   hold_seconds=args.hold_seconds,
                   start_delay_s=args.start_delay, use_sonar=not args.no_sonar,
                   push_down_N=args.push_down - args.push_up)
    if args.no_sonar or args.mode in ("height", "tilt"):
        # Tilt never aborts these modes: not past 30 deg, and not the stall
        # check (a tilt held 5 s). The thrusters keep working to level it.
        plan.max_tilt_rad = math.inf
        plan.stall_s = math.inf
    if args.still_seconds is not None:
        plan.surface_cal_s = args.still_seconds
    elif args.mode != "dive":
        plan.surface_cal_s = 5.0
    if args.mode == "sequence":
        return Sequence(stab, args.sequence_data)
    if args.mode in ("hoop", "hoop-statue"):
        hoop = HoopPlan(
            start_delay_s=args.start_delay, still_s=plan.surface_cal_s, run_s=args.hold_seconds,
            buoyancy_N=0.0 if args.buoyancy is None else args.buoyancy,
            focal_px=getattr(args, "camera_focal", HoopPlan.focal_px),
            min_push_N=args.min_push, yaw_sign=args.yaw_sign, pass_speed_m_s=args.hoop_pass_speed,
            no_commit=bool(getattr(args, "hoop_no_commit", False)), use_sonar=not args.no_sonar)
        if getattr(args, "scan_height", None) is not None:
            hoop.scan_height_m = args.scan_height
        if getattr(args, "scan_lift", None) is not None:
            hoop.scan_lift_N = args.scan_lift
        for name, field in (("descend_seconds", "descend_s"), ("search_backup_seconds", "backup_s"),
                            ("max_backups", "max_backups")):
            if getattr(args, name, None) is not None:
                setattr(hoop, field, getattr(args, name))
        if args.mode == "hoop":
            return HoopMission(stab, args.vision_inbox, hoop)
        back = ReturnPlan(testudo_heading_deg=args.testudo_heading, return_s=args.return_seconds,
                          speed_per_N=hoop.pass_speed_m_s / hoop.commit_N)
        if args.return_push is not None:
            back.return_N = args.return_push
        for name, field in (("return_climb_seconds", "climb_s"), ("return_climb", "climb_N"),
                            ("surface_lift", "surface_N")):
            if getattr(args, name, None) is not None:
                setattr(back, field, getattr(args, name))
        statue = statue_plan_after_hoop(hoop, args.statue_seconds, any_statue=args.any_statue)
        return HoopThenStatue(stab, args.vision_inbox, hoop, statue, back)
    if args.mode == "statue":
        return StatueApproach(stab, args.vision_inbox, ApproachPlan(
            start_delay_s=args.start_delay, still_s=plan.surface_cal_s, run_s=args.hold_seconds,
            buoyancy_N=0.0 if args.buoyancy is None else args.buoyancy, focal_px=args.camera_focal,
            scan_lift_N=ApproachPlan.scan_lift_N if args.scan_lift is None else args.scan_lift,
            any_statue=args.any_statue, min_push_N=args.min_push,
            yaw_sign=args.yaw_sign))
    if args.mode == "edges":
        return TankEdges(stab, start_delay_s=args.start_delay, still_s=plan.surface_cal_s, speed_m_s=args.speed,
                         floor_m=args.floor_standoff, front_m=args.front_standoff, left_m=args.left_standoff,
                         legs=args.legs,
                         expected_m=(args.front_wall * FEET, args.left_wall * FEET, args.floor * FEET))
    if args.mode == "manual":
        return ManualRun(stab, plan, run_seconds=args.hold_seconds)
    if args.mode == "bench":
        return BenchTest(stab, plan)
    if args.mode == "tilt":
        return TiltHold(stab, plan)
    if args.mode == "height":
        gains = dict(max_push_up_N=MAX_PUSH_UP_N, max_push_down_N=MAX_PUSH_DOWN_N,
                     kp=args.height_kp, ki=args.height_ki, kd=args.height_kd, buoyancy_N=args.buoyancy)
        if args.no_sonar:
            return ImuHeightHold(stab, plan, **gains)
        return SonarImuHeightHold(stab, plan, hold_start=args.hold_height is None, **gains)
    if args.mode == "dive":
        plan.hold_seconds = math.inf
        return CalibrationDive(stab, plan)
    return Supervisor(stab, plan)


def start_vision(args):
    """Record the AI camera for this run unless --no-vision; None when it is off or cannot start."""
    if args.no_vision:
        return None
    from .vision_recorder import VisionRecorder
    stem = args.log or time.strftime(f"logs/{args.mode}-%Y%m%d-%H%M%S.jsonl")
    inbox = getattr(args, "vision_inbox", None)
    return VisionRecorder(stem, hoop=not args.vision_no_hoop, publish=inbox.path if inbox else None,
                          phase_file=getattr(args, "phase_file", None),
                          focal=args.camera_focal if args.mode in ("hoop", "hoop-statue") else None,
                          raw=args.vision_raw).start()


def detach(argv, args):
    """Start this command again in a new session, so losing ssh or Wi-Fi cannot stop it."""
    os.makedirs("logs", exist_ok=True)
    out = (os.path.splitext(args.log)[0] if args.log else time.strftime("logs/controlsd-%Y%m%d-%H%M%S")) + ".out"
    command = [sys.executable, "-u", "-m", "raspberry_pi.stabilization.runtime.controlsd"]
    command += [a for a in argv if a != "--detach"]
    if args.log and "--log" not in argv:
        command += ["--log", args.log]
    with open(out, "a") as handle:
        start = handle.tell()
        process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   start_new_session=True)
    print(f"Started controlsd in the background, process {process.pid}. Output: {out}")
    if args.log:
        print(f"Log: {args.log}")
    ready = CAMERA_ON if args.mode in CAMERA_MODES else READY
    print("Waiting for the camera to start recording (about 45 s after boot). Keep the vehicle out of the water.")
    code = follow(out, process, start=start, ready=ready, timeout=args.camera_timeout + 60)
    if code is not None:
        print(f"Nothing ran: controlsd stopped before the run started. See {out}")
        return code or 1
    print(f"It keeps running if ssh or Wi-Fi drops. Stop it early with: kill -INT {process.pid}")
    return 0


CAMERA_MODES = ("statue", "hoop", "hoop-statue")  # steer by the camera; their own countdown
CAMERA_ON = "] START_DELAY"  # camera missions start the countdown on their first frame
READY = "Ready in "  # other modes: printed after the camera is ready and the run is armed


def follow(out, process, poll_s=0.2, write=print, start=0, ready=CAMERA_ON, timeout=None, clock=time.monotonic):
    """Show the detached run's output here until the camera is recording, so the operator knows when to
    put the vehicle in the water. Returns None then, or the exit code if the run ended first. Losing ssh,
    Ctrl-C or the timeout only stops the showing; the run goes on."""
    position, partial = start, ""
    deadline = None if timeout is None else clock() + timeout
    try:
        while True:
            try:
                with open(out) as handle:
                    handle.seek(position)
                    text = handle.read()
                    position = handle.tell()
            except OSError:
                text = ""
            lines = (partial + text).split("\n")
            partial = lines.pop()
            for line in lines:
                write(line)
                if ready in line:
                    write(">>> CAMERA RECORDING: put the vehicle in the water now. The run continues on its own. <<<")
                    return None
            code = process.poll()
            if code is not None:
                if partial:
                    write(partial)
                write(f"controlsd ended with code {code}.")
                return code
            if deadline is not None and clock() > deadline:
                write("Stopped showing the output; the run goes on in the background.")
                return None
            time.sleep(poll_s)
    except KeyboardInterrupt:
        write("\nStopped showing the output; the run goes on.")
        return None

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", required=True, help="vehicle parameters JSON")
    parser.add_argument("--mode", choices=("hold", "dive", "bench", "height", "tilt", "manual", "sequence", "edges",
                                           "statue", "hoop", "hoop-statue"),
                        help="bench: out of water, pushes back against hand movements from where it rests; "
                             "height: in water, holds level and --hold-height on the down sonar, "
                             "without the calibration dive; tilt: in water, no sonar, holds roll and pitch "
                             "on T3, T4 and T5 only; manual: each thruster at a set percent for --hold-seconds per arm, "
                             "set with 'set N P' and 'seconds S' on the command port; "
                             "edges: in water, no link, goes down to the floor, forward to the front wall, "
                             "left to the left wall, then back up; statue: in water, no link, finds the Testudo "
                             "statue with the AI camera and touches it; hoop: finds, aligns with and passes "
                             "through the hoop; hoop-statue: the hoop, then back to the start near the surface, then the statue",
                        default="hold")
    parser.add_argument("--hold-height", type=float,
                        help="metres above the floor (height mode: default the height where the hold starts; "
                             "hold and dive: default 0.40)")
    parser.add_argument("--down-sensor", type=int, choices=(1, 2, 3),
                        help="ESP32 sensor number (1-3) of the sonar that faces down, for this run, "
                             "in place of sonar.esp32_sensor in the parameters")
    parser.add_argument("--sonar-map", help="ESP32 sensor numbers of the front, left and down sonars, "
                                            "for example 2,3,1, in place of sonar.esp32_sensor")
    parser.add_argument("--front-wall", type=float, default=7.0,
                        help="edges: feet from the vehicle to the front wall at the start (default 7)")
    parser.add_argument("--floor", type=float, default=3.0,
                        help="edges: feet from the vehicle down to the floor at the start (default 3)")
    parser.add_argument("--left-wall", type=float, default=3.0,
                        help="edges: feet from the vehicle to the left wall at the start (default 3)")
    parser.add_argument("--front-standoff", type=float, default=0.30,
                        help="edges: metres from the front sonar to the front wall to stop at (default 0.30)")
    parser.add_argument("--floor-standoff", type=float, default=0.25,
                        help="edges: metres from the down sonar to the floor to stop at (default 0.25)")
    parser.add_argument("--left-standoff", type=float, default=0.30,
                        help="edges: metres from the left sonar to the left wall to stop at (default 0.30)")
    parser.add_argument("--speed", type=float, default=EDGE_SPEED,
                        help=f"edges: metres per second the vehicle moves (default {EDGE_SPEED}, 0.01-0.10)")
    parser.add_argument("--legs", default=",".join(LEGS),
                        help=f"edges: legs in order, any of {', '.join(LEGS)} (default {','.join(LEGS)})")
    parser.add_argument("--max-active", type=int, choices=range(1, 7), metavar="1-6",
                        help="most thrusters running at once for this run (default control.max_active_thrusters, 6: no cap)")
    parser.add_argument("--max-seconds", type=float,
                        help="time limit for the whole run in any mode, sequences included, counted from when "
                             "the camera is ready and the countdown starts (countdown and still period "
                             "included); the thrusters stop and the video closes when it is reached")
    parser.add_argument("--hold-seconds", type=float,
                        help="run length (default 60; statue mode: 200, the navigation time after the camera starts, "
                             "the start delay and the still period)")
    parser.add_argument("--camera-focal", type=float, default=ApproachPlan.focal_px,
                        help=f"statue or hoop mode: camera focal length in pixels at 1280 wide, in water "
                             f"(default {ApproachPlan.focal_px:g}: the 965 px lens value times 1.33)")
    parser.add_argument("--start-delay", type=float, default=2.0,
                        help="seconds after arm before the still period (default 2)")
    parser.add_argument("--still-seconds", type=float,
                        help="still period that measures gyro bias and level, thrusters off "
                             "(default 5, the dive 10)")
    parser.add_argument("--log", help="JSONL log, one line per control step")
    parser.add_argument("--dive-output", help="new parameters file for the calibration dive's results")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--token", help="required after 'arm' when set")
    parser.add_argument("--dry-run", action="store_true",
                        help="never drive thrusters: PWM stays zero, everything else runs (bench timing)")
    parser.add_argument("--allow-unverified", action="store_true",
                        help="accept unverified calibration; only together with --dry-run")
    parser.add_argument("--no-sonar", action="store_true",
                        help="hold mode without sonar: hold roll, pitch and heading only; the vehicle floats. "
                             "Hoop mode: ignore the down sonar while searching")
    parser.add_argument("--push-up", type=float, default=0.0,
                        help=f"with --no-sonar, a fixed upward push in newtons for a vehicle that sinks, "
                             f"at most {MAX_PUSH_UP_N}")
    parser.add_argument("--push-down", type=float, default=0.0,
                        help=f"with --no-sonar, a fixed downward push in newtons, at most {MAX_PUSH_DOWN_N}")
    parser.add_argument("--height-kp", type=float,
                        help=f"height mode PID: newtons per metre of height error (default {HeightHold.KP_N_PER_M})")
    parser.add_argument("--height-ki", type=float,
                        help=f"height mode PID: newtons per metre-second (default {HeightHold.KI_N_PER_M_S})")
    parser.add_argument("--height-kd", type=float,
                        help=f"height mode PID: newtons per m/s of vertical speed (default {HeightHold.KD_N_PER_M_S})")
    parser.add_argument("--any-statue", action="store_true",
                        help="statue mode: ignore the reflection detection and steer to the first statue the "
                             "camera sees, keeping that one while it is in view")
    parser.add_argument("--yaw-sign", type=float, choices=(1.0, -1.0), default=1.0,
                        help="statue mode: -1 reverses every turning push, for T1 and T2 wired the other way "
                             "round. The run also flips it on its own when a push turns the vehicle the "
                             "wrong way, and prints a warning")
    parser.add_argument("--min-push", type=float, default=ApproachPlan.min_push_N,
                        help=f"statue mode: smallest push per thruster in newtons; smaller pushes go out as "
                             f"pulses of this size (default {ApproachPlan.min_push_N:g}, about 29%% PWM, the "
                             f"dof_check level that moved the vehicle; 0 sends small pushes as they are)")
    parser.add_argument("--scan-height", type=float,
                        help=f"hoop mode: height of the vehicle's centre above the floor to search at, held by the "
                             f"down sonar when it gives a reading that passes its checks (default "
                             f"{HoopPlan.scan_height_m:g}; the hoop's centre is at 0.15). --no-sonar ignores the "
                             f"sonar for the run")
    parser.add_argument("--scan-lift", type=float,
                        help=f"statue or hoop mode: push up in newtons while it sweeps, for a vehicle that sinks "
                             f"slowly (statue default {ApproachPlan.scan_lift_N:g}; hoop default "
                             f"{HoopPlan.scan_lift_N:g}, since the hoop is on the floor; 0 turns it off)")
    parser.add_argument("--buoyancy", type=float,
                        help="height mode: net buoyancy in newtons to start from, negative if it sinks "
                             "(default 0, neutral, with the sonar; hydro.net_buoyancy_N with --no-sonar); "
                             "the PID integral then learns the real value")
    parser.add_argument("--attitude-bandwidth", type=float,
                        help="attitude loop speed in rad/s; the tilt gain grows with its square "
                             f"(default {TILT_ATTITUDE_BANDWIDTH} in tilt mode, {GENTLE_ATTITUDE_BANDWIDTH} with --no-sonar "
                             "or --mode height, else the params value)")
    parser.add_argument("--max-percent", type=float,
                        help=f"PWM cap for every motor in this run, 10-100 (default {TILT_MAX_PERCENT:.0f} in tilt mode, "
                             "else motor.max_percent from the parameters)")
    parser.add_argument("--sequence", help="sequence mode: JSON file of steps to run with no link "
                                           "(raspberry_pi/stabilization/sequences/)")
    parser.add_argument("--auto-arm", action="store_true",
                        help="arm at start without a command (always on in sequence mode)")
    parser.add_argument("--detach", action="store_true",
                        help="keep running after the ssh session or Wi-Fi drops: start again in its own "
                             "session with output in logs/<log name>.out, then return")
    parser.add_argument("--live", action="store_true",
                        help="also print roll, pitch and each vertical thruster's direction every 0.5 s "
                             "in HOLD; the log has them either way")
    parser.add_argument("--bus", type=int, default=1)
    parser.add_argument("--gpiochip", type=int)
    parser.add_argument("--pwm-map", help="ESP32 PWM channels for Pi motors 1-6, as in motor_control.py")
    parser.add_argument("--realtime", action="store_true", help="SCHED_FIFO priority (needs root or CAP_SYS_NICE)")
    parser.add_argument("--no-vision", action="store_true",
                        help="do not record the AI camera; by default every run saves <log>-vision.mp4 and "
                             "<log>-vision.jsonl from the segmentation model on the IMX500")
    parser.add_argument("--camera-timeout", type=float, default=300.0,
                        help="seconds to wait for the camera and its model before giving up without starting "
                             "the motors (default 300)")
    parser.add_argument("--vision-raw", action="store_true",
                        help="also save <log>-vision-raw.mp4, the camera image with no overlays, for labelling "
                             "training frames (more Pi CPU: a lower vision frame rate)")
    parser.add_argument("--vision-no-hoop", action="store_true",
                        help="leave out the cylinder pose solver (less Pi CPU); the 2D hoop target the hoop "
                             "mission steers on is always computed")
    parser.add_argument("--hoop-pass-speed", type=float, default=HoopPlan.pass_speed_m_s,
                        help="hoop mode: forward speed in m/s under the commit push, for timing the blind pass "
                             f"(default {HoopPlan.pass_speed_m_s:g}; time it in the tank)")
    parser.add_argument("--hoop-no-commit", action="store_true",
                        help="hoop mode: end the run once lined up with the hoop axis at the stand-off, "
                             "without going through: a tank test of the line-up")
    parser.add_argument("--descend-seconds", type=float,
                        help=f"hoop mode: push down this long after the still period, toward the hoop on the "
                             f"floor (default {HoopPlan.descend_s:g}; 0 skips it)")
    parser.add_argument("--search-backup-seconds", type=float,
                        help=f"hoop mode: reverse this long after a sweep that sees no hoop, then sweep again "
                             f"(default {HoopPlan.backup_s:g}, about 0.4 m)")
    parser.add_argument("--max-backups", type=int,
                        help=f"hoop mode: most back-ups after empty sweeps, so the stern stays off the end wall "
                             f"(default {HoopPlan.max_backups})")
    parser.add_argument("--testudo-heading", type=float,
                        help="hoop-statue mode: heading to face before looking for Testudo, in degrees from the "
                             "launch heading, + to starboard (default 0: forward again, the way it faced at the start)")
    parser.add_argument("--return-seconds", type=float,
                        help="hoop-statue mode: back up toward the start for this long instead of the "
                             "dead-reckoned distance")
    parser.add_argument("--return-climb-seconds", type=float,
                        help=f"hoop-statue mode: climb this long after the hoop, toward the surface "
                             f"(default {ReturnPlan.climb_s:g})")
    parser.add_argument("--return-climb", type=float,
                        help=f"hoop-statue mode: upward push in newtons while climbing, on top of the push that "
                             f"held height in the hoop leg (default {ReturnPlan.climb_N:g})")
    parser.add_argument("--return-push", type=float,
                        help=f"hoop-statue mode: reverse push in newtons on T1 and T2 together while backing up "
                             f"to the start (default {ReturnPlan.return_N:g}, about 0.22 m/s)")
    parser.add_argument("--surface-lift", type=float,
                        help=f"hoop-statue mode: upward push in newtons on top of the hold after the climb, to "
                             f"stay near the surface while backing up to the start (default "
                             f"{ReturnPlan.surface_N:g})")
    parser.add_argument("--statue-seconds", type=float,
                        help="hoop-statue mode: time to find and touch Testudo once back at the start "
                             "(default 300: about 60 s a circle of 25 deg steps, plus a 3 s sink after each of the first two; "
                             "--hold-seconds is the hoop leg's time)")
    args = parser.parse_args(argv)
    if args.mode in ("hoop", "hoop-statue"):
        if args.no_vision:
            parser.error("--mode hoop requires live hoop vision")
        for name in ("descend_seconds", "search_backup_seconds"):
            value = getattr(args, name)
            if value is not None and not (math.isfinite(value) and 0 <= value <= 30):
                parser.error(f"--{name.replace('_', '-')} must be 0-30 seconds")
        if args.scan_height is not None and not 0.15 <= args.scan_height <= 0.70:
            parser.error("--scan-height must be 0.15-0.70 m: the hoop's centre is 0.15 m up, the water 0.91 m deep")
        if args.max_backups is not None and not 0 <= args.max_backups <= 5:
            parser.error("--max-backups must be 0-5")
        if not 0 < args.hoop_pass_speed <= 0.30:
            parser.error("--hoop-pass-speed must be positive and at most 0.30 m/s")
        if not math.isfinite(args.camera_focal) or args.camera_focal <= 0:
            parser.error("--camera-focal must be positive and finite")
    if args.max_percent is not None and not 10 <= args.max_percent <= 100:
        parser.error("--max-percent must be 10-100")
    if args.allow_unverified and not args.dry_run:
        parser.error("--allow-unverified needs --dry-run: do not drive thrusters on estimates")
    if args.mode == "dive" and not args.dive_output:
        parser.error("--mode dive needs --dive-output")
    if args.no_sonar and args.mode in ("dive", "bench", "tilt"):
        parser.error("--no-sonar works only with --mode hold or height: the dive needs the sonars, "
                     "and bench and tilt never use them")
    if (args.push_down or args.push_up) and (not args.no_sonar or args.mode == "height"):
        parser.error("--push-down and --push-up need --no-sonar with --mode hold; "
                     "the height hold sets its own push")
    if args.max_seconds is not None and not (math.isfinite(args.max_seconds) and args.max_seconds > 0):
        parser.error("--max-seconds must be a positive number of seconds")
    if args.hold_seconds is None:
        # Statue: 200 s of navigation, so with the 10 s countdown, 5 s still and 15 s touch and back-off the
        # whole run from the camera's first frame is under 4 minutes.
        args.hold_seconds = 200.0 if args.mode in CAMERA_MODES else 60.0
    if args.mode != "height" and any(v is not None for v in (args.height_kp, args.height_ki, args.height_kd)):
        parser.error("--height-kp, --height-ki and --height-kd need --mode height")
    if args.buoyancy is not None and args.mode not in ("height",) + CAMERA_MODES:
        parser.error("--buoyancy needs --mode height, statue, hoop or hoop-statue")
    if args.mode != "hoop-statue" and any(getattr(args, name) is not None for name in (
            "testudo_heading", "return_seconds", "return_climb_seconds", "return_climb", "surface_lift", "return_push",
            "statue_seconds")):
        parser.error("--testudo-heading, --return-seconds, --return-climb-seconds, --return-climb, "
                     "--return-push, --surface-lift and --statue-seconds need --mode hoop-statue")
    if args.mode == "hoop-statue":
        args.testudo_heading = 0.0 if args.testudo_heading is None else args.testudo_heading
        args.statue_seconds = 300.0 if args.statue_seconds is None else args.statue_seconds
        if not -180 <= args.testudo_heading <= 180:
            parser.error("--testudo-heading must be -180 to 180 deg")
        if args.return_seconds is not None and not 0 <= args.return_seconds <= 60:
            parser.error("--return-seconds must be 0-60 s")
        if args.return_climb_seconds is not None and not 0 <= args.return_climb_seconds <= 30:
            parser.error("--return-climb-seconds must be 0-30 s")
        if args.return_climb is not None and not 0 <= args.return_climb <= 0.30:
            parser.error("--return-climb must be 0-0.30 N")
        if args.return_push is not None and not 0.1 <= args.return_push <= 1.5:
            parser.error("--return-push must be 0.1-1.5 N")
        if args.surface_lift is not None and not 0 <= args.surface_lift <= 0.10:
            parser.error("--surface-lift must be 0-0.10 N")
        if not 10 <= args.statue_seconds <= 600:
            parser.error("--statue-seconds must be 10-600 s")
    if args.mode in CAMERA_MODES:
        if args.no_vision:
            parser.error("--mode statue steers by the camera: it cannot run with --no-vision")
        if args.no_sonar and args.mode == "statue":
            parser.error("--mode statue never uses the sonars; leave out --no-sonar")
        args.auto_arm = True
        if args.start_delay == 2.0:
            args.start_delay = 10.0  # time to put it in the water after a detached start
    if any(v is not None and v < 0 for v in (args.height_kp, args.height_ki, args.height_kd)):
        parser.error("PID gains must not be negative")
    if args.push_down and args.push_up:
        parser.error("give --push-down or --push-up, not both")
    if not 0 <= args.push_up <= MAX_PUSH_UP_N:
        parser.error(f"--push-up must be between 0 and {MAX_PUSH_UP_N} N")
    if not 0 <= args.push_down <= MAX_PUSH_DOWN_N:
        parser.error(f"--push-down must be between 0 and {MAX_PUSH_DOWN_N} N")

    if args.sonar_map is not None:
        try:
            args.sonar_map = [int(v) for v in args.sonar_map.split(",")]
        except ValueError:
            args.sonar_map = []
        if sorted(args.sonar_map) != [1, 2, 3]:
            parser.error("--sonar-map needs the ESP32 numbers 1, 2 and 3 once each, front,left,down: e.g. 2,3,1")
        if args.down_sensor is not None:
            parser.error("give --sonar-map or --down-sensor, not both")
    if args.mode == "edges":
        args.legs = [leg.strip() for leg in args.legs.split(",") if leg.strip()]
        if not args.legs or any(leg not in LEGS for leg in args.legs) or len(set(args.legs)) != len(args.legs):
            parser.error(f"--legs takes {', '.join(LEGS)}, each at most once")
        if not 0.01 <= args.speed <= 0.10:
            parser.error("--speed must be 0.01-0.10 m/s")
        for name in ("front_standoff", "floor_standoff", "left_standoff"):
            if not 0.15 <= getattr(args, name) <= 2.5:
                parser.error(f"--{name.replace('_', '-')} must be 0.15-2.5 m")
        args.auto_arm = True
        if args.start_delay == 2.0:
            args.start_delay = 10.0  # time to put it in the water after a detached start
    if (args.mode == "sequence") != bool(args.sequence):
        parser.error("--mode sequence and --sequence FILE go together")
    if args.mode == "sequence":
        try:
            args.sequence_data = load_sequence(args.sequence)
        except (OSError, ValueError) as error:
            parser.error(f"--sequence {args.sequence}: {error}")
        args.auto_arm = True
        if args.max_percent is None and "max_percent" in args.sequence_data:
            args.max_percent = float(args.sequence_data["max_percent"])
    if args.log is None and args.mode in ("tilt", "sequence", "height", "edges") + CAMERA_MODES:
        # These runs always keep their log, for reading after the vehicle is back.
        os.makedirs("logs", exist_ok=True)
        name = "seq-" + args.sequence_data.get("name", "run") if args.mode == "sequence" else args.mode
        args.log = time.strftime(f"logs/{name}-%Y%m%d-%H%M%S.jsonl")
    if args.detach:
        return detach(argv if argv is not None else sys.argv[1:], args)

    params = P.load(args.params)
    if args.sonar_map is not None:
        params["sonar"]["esp32_sensor"] = list(args.sonar_map)
        print(f"Sonar map for this run: front, left, down = ESP32 sensors {args.sonar_map}")
    if args.max_active is not None:
        params["control"]["max_active_thrusters"] = args.max_active
        print(f"At most {args.max_active} thrusters at once for this run")
    if args.mode == "edges":
        # The vehicle is balanced and neutrally buoyant: the motion model
        # predicts no net buoyancy unless --buoyancy says otherwise.
        params["hydro"]["net_buoyancy_N"] = 0.0 if args.buoyancy is None else args.buoyancy
        # The target moves at --speed and the controller follows it with drag
        # fed forward. The push stays under EDGE_MAX_FORCE_N. max_speed_m_s
        # stays at its default: set to --speed it clipped the position error
        # so small that the vehicle barely moved (2026-12-07 tank run).
        params["control"]["max_force_N"] = [min(a, b) for a, b in
                                            zip(params["control"]["max_force_N"], EDGE_MAX_FORCE_N)]
    if args.down_sensor is not None:
        # Swap so the down role reads this ESP32 sensor; front and left keep the others.
        order = params["sonar"]["esp32_sensor"]
        i = order.index(args.down_sensor)
        order[i], order[2] = order[2], order[i]
        print(f"Down sonar: ESP32 sensor {args.down_sensor} (front, left, down = {order})")
    max_percent = args.max_percent
    if max_percent is None and args.mode == "tilt":
        max_percent = TILT_MAX_PERCENT
    if max_percent is not None:
        # One cap for the planner and the output layer, for this run only.
        params["motor"]["max_percent"] = max_percent
        params["motor"]["thruster_max_percent"] = [min(cap, max_percent) for cap in P.thruster_caps(params)]
        print(f"Motor cap {max_percent:.0f}% PWM for this run")
    print("PWM caps T1-T6: " + ", ".join(f"{cap:.0f}%" for cap in P.thruster_caps(params)), flush=True)
    # The dive measures hydro and sonar, so it needs only the IMU calibration and
    # the motor map. require_verified always checks the motor map.
    # Without sonar, hold needs the same: buoyancy is not cancelled.
    sections = () if args.mode == "manual" else ("imu",) if args.mode in ("dive", "bench", "height", "tilt", "sequence", "edges") + CAMERA_MODES or args.no_sonar else ("imu", "sonar", "motor", "hydro")
    try:
        P.require_verified(params, sections)
    except RuntimeError as error:
        if not args.allow_unverified:
            print(error, file=sys.stderr)
            return 1
        print(f"Warning: {error}. Dry run only.", file=sys.stderr)

    from ... import motor_control as mc
    try:
        from gpiozero import DigitalOutputDevice
        from smbus2 import SMBus, i2c_msg
    except ImportError:
        print("Install dependencies: sudo apt install python3-gpiozero python3-smbus2", file=sys.stderr)
        return 1
    from .hal import Esp32Link, FastImu, MotorOutput

    if args.realtime:
        try:
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(50))
        except (AttributeError, PermissionError, OSError) as error:
            print(f"Real-time priority not set: {error}", file=sys.stderr)

    import signal

    def stop_on_term(_signum, _frame):
        raise KeyboardInterrupt  # same clean stop as Ctrl-C: thrusters off, DIR released

    signal.signal(signal.SIGTERM, stop_on_term)
    pwm_map = mc.parse_pwm_map(args.pwm_map) if args.pwm_map else mc.DEFAULT_PWM_MAP
    args.vision_inbox = None
    from .vision_link import phase_path, write_phase
    args.phase_file = None if args.no_vision else phase_path()
    if args.phase_file:
        write_phase(args.phase_file, "waiting for the thrusters")
    if args.mode in CAMERA_MODES:
        from .vision_link import Inbox
        args.vision_inbox = Inbox()
    mission = build_mission(params, args)
    if args.log:
        print(f"Logging every control step to {args.log}")
    log = open(args.log, "a", buffering=1 << 16) if args.log else None
    pin_factory = mc.make_gpio_factory(args.gpiochip)
    outputs = []
    server = None
    released_safely = False
    # Start the camera before the ESP32 and IMU: its network takes tens of seconds to load (minutes the first
    # time), which overlaps the start delay. It is its own low-priority process and never drives a motor.
    vision = start_vision(args)
    try:
        if vision is None and not args.no_vision:
            raise RuntimeError("the camera did not start, so the motors were not started "
                               "(--no-vision runs without it)")
        if vision is not None:
            # The thrusters are not set up until the camera and its model deliver frames, so a run never
            # starts blind and the video covers it from the countdown on.
            print(f"Waiting for the camera and its model, up to {args.camera_timeout:.0f} s "
                  "(about 45 s the first time after boot)...", flush=True)
            progress = lambda waited: print(f"  still loading the camera, {waited:.0f} s", flush=True)
            if args.mode in CAMERA_MODES:
                # Keep the vehicle still on the bench until the camera is ready: the gyro bias is read now.
                print("Keep the vehicle still out of the water until the camera is ready: "
                      "measuring the gyro bias.", flush=True)
                with SMBus(args.bus) as bench_bus:
                    try:
                        correct = ImuCorrection(params["imu"])
                        bench = BenchGyro(FastImu(bench_bus).read_motion, correct.gyro, time.monotonic)
                        sleep = bench.sample_for
                    except OSError as error:
                        print(f"IMU not readable while waiting ({error}); bias from the water instead.",
                              file=sys.stderr)
                        bench, sleep = None, time.sleep
                    ok, why = vision.wait_ready(args.camera_timeout, progress=progress, sleep=sleep)
                mission.bench_bias = None if bench is None else bench.bias()
                print("Gyro bias measured on the bench." if mission.bench_bias is not None else
                      "The vehicle never sat still for 3 s, so the gyro bias will be taken in the water.",
                      flush=True)
            else:
                ok, why = vision.wait_ready(args.camera_timeout, progress=progress)
            if not ok:
                raise RuntimeError(f"camera not ready: {why}. The motors were not started")
            print("Camera ready: frames with model output are being recorded.", flush=True)
        with SMBus(args.bus) as bus:
            link = Esp32Link(bus, i2c_msg, mc.I2C_ADDRESS, pwm_map)
            # Claim DIR only after the ESP32 acknowledges zero PWM, as motor_control.py does.
            deadline = time.monotonic() + 2.0
            while link.transact([0] * 6) is None:
                if time.monotonic() > deadline:
                    raise OSError("ESP32 did not acknowledge zero PWM; check I2C and firmware")
            make_output = mc.make_output_factory(pin_factory, DigitalOutputDevice)
            for pin in mc.DIRECTION_PINS:
                outputs.append(make_output(pin, initial_value=False))
            output = MotorOutput(link, outputs, pause_s=params["motor"]["reversal_s"],
                                 max_percent=to_pi_order(P.thruster_caps(params), params))
            output.enabled = not args.dry_run
            imu = FastImu(bus)
            for group, error in imu.optional_error.items():
                print(f"{group} unavailable: {error}", file=sys.stderr)
            runtime = Runtime(params, imu, output, mission, log=log, phase_file=args.phase_file)
            if args.live:
                runtime.live_print_every = 0.5
            if args.auto_arm:
                runtime.handle_command("arm", time.monotonic())
                if args.mode == "sequence":
                    print(f"Sequence {args.sequence}: about {total_seconds(args.sequence_data):.0f} s in all, "
                          "thrusters off at the end.", flush=True)
                if args.mode not in CAMERA_MODES:  # camera missions print their own countdown
                    delay = getattr(mission, "start_delay_s", args.start_delay)
                    print(f"Countdown started: put the vehicle in the water now. The run starts in {delay:.0f} s.",
                          flush=True)
            server = CommandServer(runtime.status, port=args.port, token=args.token).start()
            print(f"Ready in {args.mode} mode{' (dry run)' if args.dry_run else ''}. "
                  f"Status v{link.version} firmware. Commands on TCP port {server.port}: status, arm, abort, stop.",
                  flush=True)
            until = None
            if args.max_seconds is not None:
                until = time.monotonic() + args.max_seconds
                print(f"Time limit: the run stops {args.max_seconds:.0f} s from now, thrusters off.", flush=True)
            try:
                runtime.run(commands=server.pending, until=until)
                if until is not None and time.monotonic() >= until:
                    print(f"Time limit of {args.max_seconds:.0f} s reached; stopping.", flush=True)
            finally:
                for _ in range(50):
                    samples = output.stop()
                    if samples is not None:
                        released_safely = True
                        break
            if args.mode == "dive" and mission.result is not None:
                print("\n".join(mission.result["report"]))
                P.save(mission.result["params"], args.dive_output)
                print(f"Wrote {args.dive_output}. Review the report before using it.")
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception as error:
        print(f"controlsd error: {error}", file=sys.stderr)
        return 1
    finally:
        if server is not None:
            server.close()
        if not released_safely and outputs:
            time.sleep(1.1)  # let the ESP32 watchdog zero PWM before DIR changes
        for out in outputs:
            try:
                out.off()
                out.close()
            except Exception:
                pass
        pin_factory.close()
        if log is not None:
            log.close()
        if vision is not None:
            vision.stop()  # last: the thrusters are already off and DIR released
        if args.vision_inbox is not None:
            args.vision_inbox.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
