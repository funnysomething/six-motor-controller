# Handoff: running the vehicle programs

This file lists the programs that run the six-thruster vehicle, what each one does, the settings it takes and the settings we recommend. The full design and test history is in `docs/stabilization-controls.md`, section 8.

## Before anything

- The Raspberry Pi 4B is at `watergate@<pi-address>` (Tailscale `100.112.131.13`). Every Pi program runs from `~/six-motor-controller` on branch `redesign-hoop-navigation`.
- Pull the latest code with `cd ~/six-motor-controller && git pull`.
- The parameters file on the Pi is `imu.json`. It holds the verified motor map and the IMU calibration. Pass it to every program as `--params imu.json`.
- Only one program can use the I2C bus, the DIR pins and the camera at a time. Before starting a run, check that no old one is still going:

  ```sh
  pgrep -af "controlsd|imx500_seg|motor_control"
  ```

  Stop a leftover run with `kill <pid>`. It turns the thrusters off before exiting.
- The sonars are unreliable. The down sonar answers on under 20% of pings, and the front and side sonars should be treated as broken. Only the hoop mission uses the down sonar, and only with strict checks. Do not rely on the sonar-based modes (`hold`, `dive`, `height` with sonar, `edges`).
- T1 and T2 turn the vehicle the opposite way to the model, so camera missions run with `--yaw-sign -1`.

## Programs at a glance

| Program | What it does | Recommended use |
| --- | --- | --- |
| `controlsd --mode hoop` | Finds the hoop on the floor with the camera, lines up and swims through it | Main competition run |
| `controlsd --mode statue` | Finds the Testudo statue with the camera and touches it | Main competition run |
| `controlsd --mode tilt`, `bench`, `sequence` | Tuning and checks of the stabilizer | Testing |
| `stab_gui` | Desktop window that starts controlsd and tunes thrust factors live | Tuning on the dock |
| `motor_control.py` | Drives the six motors by hand, with an optional GUI | Wiring and thruster checks |
| `identify_motors` | Finds which Pi motor drives which thruster | Only after rewiring |
| `calibrate_imu` | Calibrates the IMU | Only after moving the IMU |
| `run_imx500_seg.sh` | Runs the camera and segmentation model on its own | Camera checks and recording |
| `sonar_log` | Prints and logs the three sonars | Sonar checks |
| `sequence_report`, `tilt_view` | Read a run log after the run | After every in-water test |

Every `controlsd` command below is run on the Pi as `python3 -m raspberry_pi.stabilization.runtime.controlsd ...`.

## controlsd: the controller

`controlsd` is the 50 Hz control loop. It reads the IMU and the sonars, runs the chosen mode, and sends PWM to the ESP32. By default every run also records the AI camera: `logs/<mode>-<time>-vision.mp4`, `-vision.jsonl` and `-vision.out` sit next to the run log `logs/<mode>-<time>.jsonl`. The console output of a detached run goes to `logs/<mode>-<time>.out`.

The camera takes about 45 s to load the model the first time after boot. Keep the vehicle still on the bench during that time, because controlsd measures the gyro bias then. If no camera frame arrives within `--camera-timeout`, controlsd stops with "camera not ready" and never starts the motors.

### Settings for every mode

| Setting | Default | What it does |
| --- | --- | --- |
| `--params FILE` | required | Vehicle parameters, `imu.json` |
| `--mode` | `hold` | `hoop`, `statue`, `tilt`, `bench`, `height`, `manual`, `sequence`, `edges`, `hold`, `dive` |
| `--detach` | off | Keeps running after SSH or Wi-Fi drops. Use it for every in-water run. Output goes to `logs/<name>.out` |
| `--dry-run` | off | Runs everything but keeps PWM at zero. Use it on land to check a mode |
| `--allow-unverified` | off | Accepts an unverified calibration. Only works with `--dry-run` |
| `--hold-seconds S` | 200 in hoop and statue, 60 otherwise | Length of the run after the still period |
| `--max-seconds S` | none | Hard time limit for the whole run, counted from when the camera is ready |
| `--start-delay S` | 10 in camera modes, 2 otherwise | Countdown to put the vehicle in the water |
| `--still-seconds S` | 5 | Thrusters off while it measures level |
| `--max-percent P` | from params, 50 | PWM cap for every motor, 10 to 100 |
| `--max-active N` | 3 | Most thrusters running at once |
| `--yaw-sign 1 or -1` | 1 | Reverses every turning push. Use `-1` on this vehicle. Hoop mode never changes it; statue mode flips it if a push turns the wrong way |
| `--camera-focal PX` | 1283 | Focal length in pixels at 1280 wide, in water |
| `--camera-timeout S` | 300 | Seconds to wait for the camera before giving up |
| `--no-vision` | off | No camera recording. Refused in hoop and statue modes |
| `--vision-no-hoop` | off | Skips the old cylinder pose solver, which saves Pi CPU. The hoop mission does not need it |
| `--vision-raw` | off | Also saves the video with nothing drawn on it, for labelling |
| `--live` | off | Prints roll, pitch and thruster directions every 0.5 s |
| `--realtime` | off | Real-time priority for the control loop. Needs root |
| `--log FILE` | `logs/<mode>-<time>.jsonl` | Run log, one line per control step |

### Hoop mode

The vehicle starts roughly facing the hoop. It then goes through these phases:

1. DESCEND: dives toward the floor.
2. SCAN: sweeps ±40° to find the hoop.
3. BACK_UP: if the sweep sees nothing, it reverses about 0.4 m and sweeps again. After two back-ups it sweeps ±60° and ±120° in place.
4. POINT: turns to the hoop's opening, heaves level with it and closes to about 0.6 to 0.77 m.
5. LINE_UP: centres itself on the hoop's axis to a few millimetres.
6. COMMIT: pushes forward, steering on the opening.
7. BLIND: once the hoop fills the frame, it pushes forward on a timer through the hoop and stops.

During the search, the down sonar holds the vehicle at `--scan-height` whenever it gives a reading that passes its checks. With no good readings, the search runs on the camera alone.

| Setting | Default | What it does |
| --- | --- | --- |
| `--buoyancy N` | 0 | Starting guess of net buoyancy in newtons, negative if it sinks. The run refines it during LINE_UP |
| `--scan-height M` | 0.20 | Height of the vehicle's centre above the floor while searching, 0.15 to 0.70. The hoop's centre is 0.15 m up |
| `--no-sonar` | off | Ignores the down sonar for this run |
| `--descend-seconds S` | 4 | Dive time at the start, 0 to 30. 0 skips the dive |
| `--search-backup-seconds S` | 4 | Reverse time after an empty sweep, about 0.4 m |
| `--max-backups N` | 2 | Back-ups before sweeping wider in place, 0 to 5 |
| `--hoop-pass-speed M_S` | 0.10 | Forward speed under the commit push, used to time the blind pass. Measure it in the tank |
| `--hoop-no-commit` | off | Stops once lined up at the stand-off, without going through. Tests the line-up |
| `--scan-lift N` | 0 | Steady upward push while sweeping |

**Recommended steps.** Run them in order.

1. On land, with the vehicle on a table. This checks the camera and the phases with the thrusters off:

   ```sh
   python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode hoop --yaw-sign -1 --vision-no-hoop --dry-run
   ```

2. In the tank, line up only:

   ```sh
   python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode hoop --yaw-sign -1 --vision-no-hoop --hoop-no-commit --detach
   ```

3. In the tank, the full pass:

   ```sh
   python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode hoop --yaw-sign -1 --vision-no-hoop --buoyancy 0 --detach
   ```

   Set `--buoyancy` to match the vehicle that day. Use 0 when it floats neutral and about `-0.08` when it sinks slowly. Before the first full pass, time a 0.35 N forward push over a taped 1 m and pass the speed as `--hoop-pass-speed`.

### Statue mode

The vehicle sweeps to find the Testudo statue, turns to it and approaches. It touches the statue, backs off and stops. It never uses the sonars.

| Setting | Default | What it does |
| --- | --- | --- |
| `--yaw-sign 1 or -1` | 1 | Use `-1`. The run also flips the sign itself if a push turns it the wrong way |
| `--any-statue` | off | Steers to the first statue seen, even one marked as a reflection |
| `--min-push N` | 0.1 | Smallest push per thruster. Smaller pushes go out as pulses |
| `--scan-lift N` | 0.45 | Upward push while sweeping, for a vehicle that sinks. 0 turns it off |
| `--buoyancy N` | 0 | Net buoyancy, negative if it sinks |

**Recommended:**

```sh
python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode statue --yaw-sign -1 --vision-no-hoop --detach
```

### Testing and tuning modes

| Mode | What it does | Recommended command |
| --- | --- | --- |
| `tilt` | In water, holds roll and pitch on T3, T4 and T5. No sonar | `--mode tilt --hold-seconds 60` |
| `bench` | Out of water. Pushes back when you tilt it by hand, to check thruster directions | `--mode bench --hold-seconds 120`, then `arm` on port 5005 |
| `sequence` | Runs a timed list of steps from `raspberry_pi/stabilization/sequences/` with no link | `--mode sequence --sequence raspberry_pi/stabilization/sequences/dof_check.json --detach` |
| `manual` | Each thruster at a set percent, set over the command port | Use `stab_gui --mode manual` instead |
| `height --no-sonar` | Holds level with a fixed buoyancy push | `--mode height --no-sonar --buoyancy -0.6 --hold-seconds 60` |
| `hold`, `dive`, `height`, `edges` | Depend on the sonars | Not recommended until the sonars are fixed |

The sequences are `dof_check` (one push per direction), `tilt_tuning` (attitude gains), `pulse_calibration` (trim and per-thruster response), `vertical_check`, `sonar_check` and `find_down` (which sonar faces down).

Settings for the tuning modes:

| Setting | What it does |
| --- | --- |
| `--attitude-bandwidth RAD_S` | Attitude loop speed. The default is 2.5 with `--no-sonar`, `tilt` and `height` |
| `--push-up N`, `--push-down N` | Fixed vertical push with `--mode hold --no-sonar`. At most 1.4 N up or 1 N down |
| `--height-kp`, `--height-ki`, `--height-kd` | Height PID gains for `--mode height` |
| `--down-sensor 1-3`, `--sonar-map F,L,D` | Which ESP32 sonar faces down, or all three roles. The default map is front 1, left 3, down 2 |
| `--auto-arm` | Arms without a command. Always on in the camera modes and in sequences |
| `--port`, `--token` | Command port, 5005, and an optional `arm` password |

Commands on the port: connect with `nc <pi-address> 5005`, then type `arm`, `stop`, `abort` or `status`.

## Other programs on the Pi

### stab_gui: stabilization window

A desktop window on the Pi. It starts controlsd in a chosen mode, shows roll, pitch and heading, and has a thrust-factor slider for each thruster. Save thrust factors writes them to `imu.json` and `motors.json`.

```sh
python3 -m raspberry_pi.stabilization.runtime.stab_gui
```

Settings: `--params` (default `imu.json`), `--mode` (default `tilt`), `--hold-seconds` (default 3600), `--connect HOST` to attach to a controlsd already running.

### motor_control.py: manual motor control

Drives each motor by hand over I2C to the ESP32, with a GUI that also shows the IMU, the sonars and the camera.

```sh
python3 raspberry_pi/motor_control.py --gui --params motors.json
```

Settings: `--gui`; `--params` (enables six-axis drive from a verified motor map); `--no-imu`; `--no-camera`; `--camera-backend auto, imx500, ncnn or pytorch`; `--camera-conf` (default 0.5); `--trace-motors` (logs PWM and DIR readback); `--diagnose` (checks GPIO owners without changing pins). Close it before starting controlsd.

### identify_motors: motor map

Spins one Pi motor at a time so you can note which thruster runs, then writes the map. Run it only after rewiring.

```sh
python3 -m raspberry_pi.stabilization.identify_motors --output motors.json
python3 -m raspberry_pi.stabilization.identify_motors --verify motors.json
```

Settings: `--percent` (10 to 50, default 30); `--seconds` (0.5 to 5, default 2). The map found on 2026-12-04 is in `docs/stabilization-controls.md` section 8.1.

### calibrate_imu: IMU calibration

Run it on land with the IMU mounted. It replaces the `imu` section of the file in place.

```sh
python3 -m raspberry_pi.stabilization.calibrate_imu --params imu.json
```

Settings: `--output FILE` to write a new file instead.

### run_imx500_seg.sh: camera on its own

Checks the camera setup and runs the segmentation model with no motors. controlsd starts this itself, so you only need it to test or record the camera.

```sh
raspberry_pi/run_imx500_seg.sh --check
raspberry_pi/run_imx500_seg.sh --seconds 60 --video ~/test.mp4
```

| Setting | Default | What it does |
| --- | --- | --- |
| `--seconds S` | 60 | Run length after the first frame |
| `--conf C` | 0.4 | Score threshold for the statue |
| `--hoop-conf C` | 0.25 | Score threshold for the three hoop classes |
| `--video FILE` | none | Video with the masks drawn on it |
| `--raw-video FILE` | none | Video with nothing drawn on it, for labelling |
| `--hoop` | off | Also runs the old cylinder pose solver, logged only |
| `--focal PX` | 965 | Focal length at 1280 wide |
| `--width`, `--height`, `--fps` | 1280, 960, 15 | Camera output |

Logs go to `~/imx500-seg-logs/` unless `--log` is given. To use the 8-mask model, set `IMX500_SEG_MODEL_DIR=$PWD/testudo_training/runs/underwater_seg_trial_m8_imx/best_imx_model`.

### sonar_log: sonar check

Prints each sonar's latest reading twice a second and logs to `logs/sonar-<time>.jsonl`.

```sh
python3 -m raspberry_pi.stabilization.runtime.sonar_log
```

Settings: `--seconds S`; `--detach`; `--quiet`; `--log FILE`.

### check_dry_run: loop timing check

Arms a controlsd started with `--dry-run`, reads its status for a minute and grades loop overruns, IMU age, ESP32 replies and sonar.

```sh
python3 -m raspberry_pi.stabilization.runtime.check_dry_run
```

Settings: `--seconds` (default 60); `--host`, `--port`; `--token`; `--keep-running`.

### After a run

- `python3 -m raspberry_pi.stabilization.runtime.sequence_report logs/<run>.jsonl` gives per-step tilt, thruster use and the sonar table for sequence and edges runs.
- `python3 -m raspberry_pi.stabilization.runtime.tilt_view logs/<run>.jsonl` prints roll, pitch and thruster directions through a run. Add `--every 0.25` for more lines and `--all` to include the countdown.
- For hoop and statue runs, watch `logs/<run>-vision.mp4`. The phase is written in yellow at the top left of each frame.

## ESP32 firmware

The ESP32 S2 drives the PWM and reads the sonars. Flash it from a laptop with PlatformIO:

```sh
pio run -e six-motor-i2c -t upload
```

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| "camera not ready" | Read `logs/<run>-vision.out`. It names the cause |
| `vision.out` says "Device or resource busy" | An old run still holds the camera. Find it with `pgrep -af "controlsd\|imx500_seg"` and stop it |
| `vision.out` says "Camera frontend has timed out" | The camera answers but sends no frames: the ribbon cable is loose. Power off, reseat both ends, and test with `rpicam-hello -t 5000 --nopreview` |
| `rpicam-hello` says "No cameras available" | The ribbon is out or the camera is not detected. Power off and reseat it |
| The Pi does not boot after `sudo poweroff` | Cut and restore the power, or briefly connect header pins 5 and 6. With no LEDs at all, the board gets no 5 V: test the supply, then power the bare board with everything unplugged |
| The vehicle turns the wrong way | Check `--yaw-sign -1`. Camera missions also flip it on their own and print a warning |
| A thruster seems weak | Lower its `motor.water_scale` in `imu.json`, or use the slider in `stab_gui` |
