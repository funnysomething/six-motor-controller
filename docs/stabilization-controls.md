# Underwater stabilization controls design

Status: proposal, 2026-12-03. Branch `claude/underwater-stabilization-controls-3abf58`, fast-forwarded onto `claude/underwater-vision-implementation` at `2749f75`.

This document designs autonomous six-degree-of-freedom station keeping for the six-thruster vehicle. The controller holds roll, pitch, yaw and position against external forces. It also defines the calibration stages that measure IMU errors, thruster force, buoyancy and hydrodynamic response, and turns those measurements into controller gains.

## 1. Requirements

### Functional

1. Hold roll and pitch at a commanded value, normally level, with no operator in the loop.
2. Hold yaw at a captured or commanded heading.
3. Hold position in the tank: height above the floor from the down sonar, distance from the front wall from the forward sonar, and distance from the left wall from the left sonar.
4. Reject external forces: a push by hand, a tether pull, buoyancy error, thruster wash reflected off walls, and battery sag that weakens thrust.
5. Accept setpoints from a mission layer. The vision pipeline will later send hoop and Testudo relative targets through this interface.
6. Run a calibration stage that measures thruster force per motor, net buoyancy, center of buoyancy offset, added mass and drag, and computes gains from those values.
7. Run an IMU calibration stage: gyro bias, accelerometer bias and scale, magnetometer hard and soft iron, sensor-to-body rotation, and magnetic interference from each thruster.
8. Fail to a safe state. Thrusters stop and the vehicle floats to the surface.

### Non-functional targets

These targets assume the simulator's estimated vehicle parameters. Pool tests will confirm or revise them.

| Quantity | Target after a 0.5 N or 0.02 N·m step disturbance |
|---|---|
| Roll and pitch | within ±3° in steady state, back within 3° in 3 s |
| Yaw, magnetometer trusted | within ±5°, back in 5 s |
| Height above floor | within ±5 cm, back in 10 s |
| Front and left wall distance | within ±10 cm, back in 15 s |
| Attitude loop rate | 100 Hz IMU read, 50 Hz control output |
| Fault reaction | thrusters at zero within 100 ms of a detected fault, 1 s worst case through the ESP32 watchdog |

### Constraints found in the code

| Constraint | Source | Effect on the design |
|---|---|---|
| APISQUEEN BM70 brushed thrusters, 2S, 28 W, on Cytron MDD10A drivers driven by PWM plus DIR. The Pi pauses 0.5 s at zero PWM before DIR flips. Cytron's truth table shows the MDD10A brakes while PWM is low. | `raspberry_pi/motor_control.py`, team answers | A thruster that changes sign is unavailable for 0.5 s. The design avoids sign changes on the vertical group and handles them on the horizontal group. |
| DIR lines are Pi GPIO. PWM comes from the ESP32 over I2C at 100 kHz with a 1 s watchdog. | `src/six_motor_i2c.cpp` | The Pi control process must own both the I2C bus and the DIR lines. |
| Three DFRobot SEN0598 sonars, 20 to 3000 mm, polled one at a time every 100 ms. Each sonar updates every 300 ms. | `include/underwater_uart.h` | Position feedback is 3.3 Hz per axis. Position loops must be slow, near 0.1 Hz bandwidth. |
| SEN0140 IMU: ADXL345 accelerometer, ITG3200 gyro, QMC5883 or HMC5883 compass, BMP280. The current driver reads one chip per call. | `raspberry_pi/sen0140.py` | The driver must read accelerometer and gyro every cycle at 100 Hz. |
| The BMP280 sits in the sealed enclosure air. | `codex/bluerov1-stabilization` STABILIZATION.md | It cannot measure depth. It can detect a leak or overheating as a rise in enclosure pressure or temperature. |
| Tank is 7 × 3 × 3 ft, about 2.13 × 0.91 × 0.91 m. | simulator README | All three walls the sonars face stay inside the 3 m sonar range. |

### Prior work to reuse

`codex/bluerov1-stabilization` built leveling, bottom clearance hold and gated magnetic heading. It did not use T6 or the forward and left sonars. These parts transfer directly:

- Status protocol v2 with per-sonar sequence number and measurement age.
- Nonblocking reversal scheduler that acknowledges zero PWM before changing DIR.
- Fusion attitude filter with the magnetometer kept out of roll and pitch, plus the magnetic health gates.
- `calibrate_control.py` gyro, six-face accelerometer and ellipsoid magnetometer fits.

The simulator worktree `six-motor-controller-simulation` already models the thrusters, sonar cones, reversal coast and buoyancy at 240 Hz. Its `config.js` geometry is the source of the numbers below.

## 2. High-level design

### Frames and sign conventions

- Body frame: X forward, Y starboard, Z down. Positive roll lowers the starboard side, positive pitch raises the nose, positive yaw turns to starboard. This matches the earlier branch. The simulator uses Z up and Y port, so the simulator bridge converts.
- Wall frame W: x is the distance from the front wall, y is the distance from the left wall, z is the height above the floor. Station keeping targets live in this frame. Heading 0 means the forward sonar faces the front wall squarely.

### Components

```text
 Raspberry Pi                                                         ESP32
┌───────────────────────────────────────────────────────────────┐  ┌───────────────────┐
│ vision process (IMX500)        mission / operator client      │  │                   │
│   hoop, Testudo state ─┐          setpoints, arm, abort ─┐    │  │  PWM x6 (LEDC)    │
│                        ▼                                 ▼    │  │  SEN0598 x3 UART  │
│ controlsd, one process, SCHED_FIFO, owns I2C bus and DIR GPIO │  │  1 s watchdog     │
│ ┌──────────┐  ┌─────────────┐  ┌───────────┐  ┌────────────┐  │  │                   │
│ │ IMU      │─▶│ attitude    │─▶│ attitude  │─▶│ wrench     │  │  └─────────▲─────────┘
│ │ driver   │  │ filter      │  │ control   │  │ sum + bias │  │       I2C  │ status v2
│ │ 100 Hz   │  │ (Fusion)    │  └───────────┘  └─────┬──────┘  │  ┌─────────┴─────────┐
│ └──────────┘  └──────┬──────┘  ┌───────────┐        ▼         │  │ ESP32 link 20 Hz  │
│ ┌──────────┐  ┌──────▼──────┐  │ position  │  ┌────────────┐  │  │ PWM %, sonar      │
│ │ sonar    │─▶│ position KF │─▶│ control   │─▶│ allocator  │──┼─▶│ ranges with age   │
│ │ samples  │  │ + disturb.  │  │ 10 Hz     │  │ B⁻¹ + prio │  │  └───────────────────┘
│ └──────────┘  └─────────────┘  └───────────┘  └─────┬──────┘  │  ┌───────────────────┐
│                                                     ▼         │  │ DIR GPIO x6       │
│ supervisor: modes, faults ◀──── thrust map + reversal manager ┼─▶│ (Pi header)       │
│ calibration runner ─▶ vehicle_params.json   log 100 Hz        │  └───────────────────┘
└───────────────────────────────────────────────────────────────┘
```

The control code runs on the Pi as one process, `controlsd`. The ESP32 stays a PWM and sonar peripheral with a watchdog. Section 5 explains the choice.

### Data flow per cycle

| Rate | Step |
|---|---|
| 100 Hz | Read ADXL345 and ITG3200 in two burst reads. Update the attitude filter. |
| 10 Hz | Read the compass. Apply motor interference correction and health gates. |
| 50 Hz | Attitude controller produces body torques. Position controller output is held from its last 10 Hz update. Add the buoyancy and gravity feedforward. Allocate to six thruster forces. Convert forces to signed PWM. Send through the reversal manager. |
| 20 Hz | ESP32 transaction: PWM command out, acknowledgement and three sonar blocks in. |
| 3.3 Hz per sonar | Each fresh sonar sample, identified by its sequence number, updates the position filter with its true measurement time. |
| 1 Hz | Enclosure pressure and temperature check. Battery voltage, if a sensor is added. |

### Interfaces

Setpoint message, from mission or vision, over a Unix datagram socket:

```json
{"schema": 1, "t_ns": 0, "expires_ns": 0,
 "mode": "hold",
 "position_w_m": [0.80, 0.45, 0.40], "position_mask": [true, true, true],
 "yaw_deg": 0.0, "roll_deg": 0.0, "pitch_deg": 0.0,
 "max_speed_mps": 0.10, "max_yaw_rate_dps": 15}
```

An expired setpoint makes `controlsd` hold the last position it reached, not the old target. A masked axis is held at its current estimate. The vision schema already carries `expires_ns` and a reserved `vehicle_tank_xyz_m`. When vision fills that field, the position filter takes it as one more measurement.

State message, published at 20 Hz: mode, attitude, wall-frame position and velocity with standard deviations, estimated disturbance force, thruster forces and PWM, saturation flags, faults and calibration ID.

## 3. Deep dive

### 3.1 Thruster geometry and allocation

Positions come from the simulator config, converted to body axes in metres. Positive force for T3 to T5 means upward on the vehicle, along body −Z. Positive force for T6 means starboard.

| Thruster | Position x, y, z | Force axis | Spin from the slide |
|---|---|---|---|
| T1 | 0, +0.104, 0 | +X | CW |
| T2 | 0, −0.104, 0 | +X | CCW |
| T3 | +0.125, +0.095, 0 | −Z | CW |
| T4 | +0.125, −0.095, 0 | −Z | CCW |
| T5 | −0.125, 0, 0 | −Z | CCW |
| T6 | 0, 0, +0.065 | +Y | CW |

The body wrench τ = [X, Y, Z, K, M, N] equals B·f, where f holds the six thruster forces in newtons:

```text
        T1      T2      T3      T4      T5      T6
X  [  1       1       0       0       0       0     ]
Y  [  0       0       0       0       0       1     ]
Z  [  0       0      -1      -1      -1       0     ]
K  [  0       0     -0.095  +0.095    0     -0.065  ]
M  [  0       0     +0.125  +0.125  -0.125    0     ]
N  [ -0.104  +0.104   0       0       0       0     ]
     + propeller reaction torque k_q·s_i on the axis of each thruster
```

B is square and full rank, so every wrench has one exact solution. With U = −Z as the upward force and the reaction torques ignored, the inverse is:

```text
f1 = 0.5 X − 4.81 N
f2 = 0.5 X + 4.81 N
f3 = 0.25 U + 2 M − 5.26 K − 0.342 Y
f4 = 0.25 U + 2 M + 5.26 K + 0.342 Y
f5 = 0.5 U − 4 M
f6 = Y
```

Three facts follow from this inverse:

- T5 carries half of all heave force while T3 and T4 carry a quarter each. T5 saturates first, so vertical capacity at level attitude is twice the maximum of T5, not three times.
- T6 sits 65 mm below the center of gravity, so sway force also rolls the vehicle. The allocator cancels that roll through T3 and T4 automatically.
- The slide says reaction torques cancel. They cancel only for particular command mixes. T4 and T5 both spin CCW and T3 spins CW, so pure heave leaves a net yaw torque. The allocator uses the reaction coefficient k_q measured in calibration, and T1 and T2 cancel the remainder.

Saturation handling uses priorities. The allocator first solves roll, pitch and the buoyancy feedforward. Heave, then yaw, then surge and sway fill the remaining thrust range. An axis that does not fit is scaled down and its integrator freezes. The implementation solves a 6×6 linear system for each priority level and checks each thruster's limits, under 1 ms in numpy at 50 Hz.

Thruster health and reversals use the same code path. A failed thruster, or one in its 0.5 s reversal coast, has its column removed. The allocator then solves the reduced system by weighted least squares with the same priorities. Losing T6 gives up sway. Losing T5 gives up independent pitch, and the vehicle holds heave and roll only. This matches the slide's claim that the vehicle survives a thruster failure, at the cost of one controlled axis.

### 3.2 Positive buoyancy bias

Three vertical thrusters have no spare degree of freedom. If the vehicle is neutrally buoyant, a vertical thruster swings through zero thrust whenever roll or pitch corrections change sign. Every crossing costs 0.5 s of coast. That delay alone can make the attitude loop oscillate.

The design trims the vehicle slightly positive, so the vertical group always pushes down. Using the inverse above with bias b newtons and a level hover, f3 = f4 = −b/4 and f5 = −b/2. A thruster keeps its sign while:

- roll moment |K| < 0.0475·b, the T3/T4 limit;
- pitch moment |M| < 0.125·b, a limit T3, T4 and T5 reach together.

With the simulator's 12 mm center of buoyancy offset, a 5° roll disturbance needs about 0.02 N·m to correct. That requires b ≥ 0.42 N. The design target at full PWM is b between 0.4 and 0.8 N, which is 40 to 80 g of extra float. This uses about a tenth of the vertical capacity, and the vehicle surfaces on any fault. Under the 50% PWM cap in section 8.1 the target is 0.3 to 0.5 N, because the cap leaves about a fifth of full force.

Mount the vertical propellers so that "push down" is each propeller's forward direction. Forward thrust is about 25% stronger than reverse, and the constant bias then uses the efficient direction.

The horizontal thrusters cannot use a bias, because there is no constant horizontal force to push against. Station keeping in still water makes T1, T2 and T6 cross zero often. The reversal manager adds hysteresis: a thruster crosses zero only after the demand stays on the other side, past 10% of its maximum, for 150 ms. Below that threshold it outputs zero thrust. While it coasts, the allocator treats it as unavailable. The position loops accept a small limit cycle of a few centimetres from this deadband.

### 3.3 Thrust map

Each thruster gets its own map from force to signed PWM. The BM70's thrust at 28 W is unpublished. A seller lists 0.4 kg for the 22 W version. The default curve uses the simulator's 2 N peak, and the calibration dive corrects the scale. The map holds:

- forward and reverse lookup tables of force against PWM percent, piecewise linear in 5% steps;
- deadband: the PWM below which no thrust appears;
- first-order time constant, about 120 ms in the simulator;
- polarity: which DIR level produces a positive force;
- in-water scale factor from system identification, which corrects bench data for hull blockage.

The inverse map adds the deadband offset, so the controller asks for force and gets it. Thrust scales with roughly the square of battery voltage. The vehicle has no voltage sensor and none will be added. An online estimator therefore adjusts one common thrust scale slowly from the heave integrator. The bench calibration records the battery voltage by multimeter, so the lookup tables state which voltage they belong to.

### 3.4 State estimation

Roll, pitch and yaw come from an attitude filter. Position comes from a separate linear Kalman filter that treats attitude as known. A full 15-state inertial filter is not worth it here. A 1° tilt error leaks 0.17 m/s² of gravity into horizontal acceleration. The vehicle's own accelerations are near 0.5 m/s², so the ADXL345 cannot dead-reckon position.

**Attitude.** Fusion's AHRS runs at 100 Hz in six-axis mode, gyro plus accelerometer, for roll and pitch, with acceleration rejection on. Yaw integrates the calibrated gyro and is corrected slowly by the compass. Each compass sample has the thruster interference correction from section 4.1 subtracted, and then must pass the earlier branch's gates: field magnitude within 20%, innovation within 15°, step within 10°. When the compass fails the gates, yaw runs on the gyro alone and the supervisor limits heading hold to rate damping after 30 s.

**Heading from the walls.** A specular sonar against a flat wall returns the perpendicular distance only while the beam is within its half-angle of the wall normal. The calibration yaw sweep in section 4.3 measures that angle. During the sweep, the yaw at which the forward range is shortest is the wall-square heading, which defines heading 0 in the wall frame. That also gives a compass-free heading reset whenever the vehicle is near a known wall.

**Position.** A 9-state linear Kalman filter in the wall frame:

```text
state  s = [p_x, p_y, p_z, v_x, v_y, v_z, d_x, d_y, d_z]
model  p' = v
       v' = R(q)·F_thrust / m_eff  −  D(v)  +  g_net  +  d
       d' = white noise, slow          (external force per unit mass)
```

F_thrust is the allocated force after the thrust map, rotated by the filter's attitude. m_eff, the drag D and the net buoyancy g_net come from calibration. The disturbance state d is the integral action for position. It estimates a steady push, such as a tether pull or a buoyancy change, and the controller cancels it by feedforward.

Each sonar measurement is the distance from the sensor, not the vehicle center, to one wall:

```text
z_front = x_front_wall − (p + R·r_front)·n_x       valid if beam within θ_valid of the wall normal
z_left  = (p + R·r_left)·n_y                        same test
z_down  = (p + R·r_down)·n_z                        same test against the floor
```

The sensor offsets r come from calibration. Each sample uses its measurement time, which is the acknowledgement time minus the protocol v2 age. The filter keeps 1 s of state history and applies late measurements at the right time.

Rejection rules:

- A sample with state 2 (no echo) or 3 (UART timeout) is dropped and counted.
- A sample outside the 3σ innovation gate is dropped. This catches the forward sonar hitting the hoop or the statue instead of the wall.
- A sample taken outside the valid beam angle is dropped.
- A repeated sequence number is ignored.

### 3.5 Control laws

```text
             10 Hz                                       50 Hz
 p_ref ──▶ [ position PD + d̂ feedforward ] ──F_w──▶ R(q)ᵀ ──F_b──┐
                     ▲ p̂, v̂, d̂ (KF)                             ▼
 q_ref ──▶ [ attitude P on quaternion error ] ─ω_ref─▶ [ rate PI ] ─τ─▶ (+) ──▶ allocator
                     ▲ q̂                                ▲ ω (gyro)    ▲
                                                                  restoring feedforward
```

**Attitude.** The outer loop applies a proportional gain to the quaternion error vector and produces a body rate command, limited to 30°/s. The inner rate loop is PI on gyro rate. Gains come from pole placement on each axis's identified model I_eff·ω' = τ − c·ω − k_restore·angle. The target bandwidth is 3 rad/s at a damping ratio of 0.8.

**Restoring feedforward.** For attitude q, the calibrated buoyancy B, weight W and center of buoyancy offset r_cb give the static wrench:

```text
F_restore = Rᵀ(q)·[0, 0, W − B]
M_restore = r_cb × (Rᵀ(q)·[0, 0, −B])
```

The controller subtracts this wrench before allocation. The attitude integrators then only absorb what calibration missed.

**Position.** PD on the wall-frame position error, plus −m_eff·d̂ from the filter, produces a wall-frame force. That force is rotated into body axes. Gains come from m_eff·ω² and 2ζω·m_eff minus the linear drag, with ω = 0.6 rad/s. The 300 ms sonar period and the 0.5 s reversal coast set that limit. Speed and force limits come from the setpoint message.

Disturbance rejection therefore has three layers: the restoring feedforward for known static forces, the filter disturbance estimate for slow unknown forces, and the loop gains for fast pushes.

### 3.6 Supervisor and modes

```text
BOOT ─▶ SELF_TEST ─▶ DISARMED ──arm──▶ SURFACE_CAL ─▶ DESCEND ─▶ HOLD ◀──▶ MISSION
             │            ▲                  │            │        │          │
             └── fault ───┴──── ABORT ◀──────┴────────────┴────────┴──────────┘
                                  │ thrusters zero, vehicle floats up
                             CAL_DIVE (from DISARMED, operator selects)
```

- SELF_TEST: IMU chips answer, all three sonars return state 1 in air or water, ESP32 acknowledges zero PWM, `vehicle_params.json` is present, verified and matches the hardware ID.
- The operator arms the vehicle over Wi-Fi while it floats at the surface. A 2 s start delay follows (`--start-delay`). Wi-Fi does not reach through water, so after the delay the vehicle runs with no link. Losing Wi-Fi is never an abort trigger. When the vehicle surfaces at the end of the run, the operator reconnects and downloads the log.
- SURFACE_CAL runs every dive. The vehicle floats still for 10 s. The supervisor reestimates gyro bias, captures level trim and checks the compass against the stored field.
- DESCEND holds attitude and ramps down force until the down sonar shows a descent, then hands over to HOLD at the target height.

ABORT triggers:

| Trigger | Threshold |
|---|---|
| IMU sample age | > 50 ms |
| Tilt | > 30° |
| Control loop overrun | 3 in a row |
| ESP32 link | acknowledgement missing for 200 ms |
| Down sonar | no valid sample for 2 s |
| Floor or wall distance | < 10 cm, measured or predicted |
| Enclosure pressure | rise > 20 hPa over the dive start value |
| Mission | operator command or mission timeout |

Losing a wall sonar is not an abort. That axis drops to velocity damping, and the vehicle holds the other axes.

## 4. Calibration stages

Every stage writes one section of `vehicle_params.json`, with a timestamp and the hardware ID. The controller refuses to arm when a required section is missing or marked unverified. The motor map and dive tools never overwrite a file. The IMU tool replaces its section in place, writes nothing when a check fails, and clears the dive's verified flags if the IMU's level moves.

```json
{"schema": 1, "calibration_id": "2026-12-10-a", "hardware_id": "...",
 "imu":       {"body_rotation": [[...]], "gyro_bias_dps": [...], "accel_bias_g": [...],
               "accel_scale": [...], "mag_hard": [...], "mag_soft": [[...]],
               "mag_motor_comp": [[...]], "verified": false},
 "sonar":     {"offsets_m": [[...]], "valid_beam_deg": 0, "verified": false},
 "thrusters": [{"id": 1, "polarity": 1, "pwm_channel": 3, "spin": 1,
                "fwd_lut_N": [...], "rev_lut_N": [...], "deadband_pct": 0,
                "tau_s": 0, "water_scale": 1.0, "measured_reversal_s": null,
                "bench_battery_V": 0}],
 "hydro":     {"mass_kg": 0, "net_buoyancy_N": 0, "r_cb_m": [0, 0, 0],
               "m_eff": [...], "i_eff": [...], "drag_lin": [...], "drag_quad": [...],
               "k_q_Nm_per_N": 0, "verified": false},
 "gains":     {"derived_from": "2026-12-10-a", "attitude": {...}, "position": {...}}}
```

### 4.0 Motor identification

Run this before any other stage, and again after any rewiring. The controller works in thruster labels T1 to T6 from the thruster diagram. The motor tool works in Pi motor numbers 1 to 6, the DIR pin order. Nothing guarantees those match.

```sh
python3 -m raspberry_pi.stabilization.identify_motors --output vehicle.motors.json
python3 -m raspberry_pi.stabilization.identify_motors --verify vehicle.motors.json
```

Secure the vehicle in water so the jets are visible, or hold it with every propeller clear. The tool spins each Pi motor forward, then reverse, at 30% for 2 s. For each spin, answer which diagram thruster ran and which way its water jet went. The tool then:

- records which Pi motor drives each thruster (`motor.pi_motor`) and the sign that pushes it along its axis (`motor.polarity`);
- reports a motor whose jet goes the same way for both commands. Its DIR pin and PWM channel go to different drivers, so `--pwm-map` or the wiring needs fixing;
- reports a jet that points the wrong way for the thruster named, such as T6 blowing forward. Either the label or the mounting is wrong;
- reports thrusters that never ran, ran twice, or ran together.

It writes a new file only when all six check out. `--verify` then spins each thruster by its label and asks whether the jet went the expected way. `require_verified` refuses to arm until `motor.map_verified` is true. The runtime converts controller outputs with `to_pi_order` before they reach `MotorController`.

### 4.1 IMU calibration

Bench stages run once per hardware build, dry, with the IMU mounted in its final position.

| Step | Procedure | Output | Check |
|---|---|---|---|
| Body rotation | Place the vehicle level, then nose up 90°, then starboard down 90°. | sensor-to-body rotation | level reads (0, 0, −1) g within 0.02 g |
| Gyro bias | 60 s still after 10 minutes of warm-up. Repeat cold to record the temperature slope. | bias and temperature slope | noise and drift match the ITG3200 datasheet |
| Accelerometer | Hold each of the six faces still for 5 s. | per-axis bias and scale | ‖a‖ = 1 g within 1% on all faces |
| Magnetometer | Rotate the assembled vehicle slowly through all orientations, away from steel. | hard iron offset, soft iron matrix | residual under 3% of field |
| Thruster interference | Vehicle still in water. Run each thruster alone at ±30, ±60 and ±100%, 3 s each. | per-thruster interference matrix in the field per unit command | corrected heading error under 5° at every point |

The interference step follows ArduPilot's compass-motor calibration: the field offset is linear in each thruster's command, Δm = Σ K_i·u_i. If the corrected error still exceeds 5°, the compass must move away from the power wiring, and heading hold uses gyro plus wall-square resets only.

Each dive, SURFACE_CAL reestimates gyro bias and level trim, which takes 10 s.

### 4.2 Thruster bench calibration

The team has no bench rig, so this stage is optional. Without it, the default quadratic curve stays in place and the calibration dive fits mass and drag in the curve's units, which keeps the controller consistent. The reversal test moved into the dive. If a rig becomes available, the procedure is below.

The rig is a submerged lever arm in a bucket. One end holds the thruster and the other presses on a kitchen scale. The script steps PWM from 0 to 100% in 5% steps, forward then reverse, holding each step for 3 s. It logs the settled scale reading and the battery voltage. It records the deadband and both lookup tables, and confirms the DIR polarity and the PWM channel map against the label on each motor. This step also replaces the manual `--pwm-map` and polarity checks.

The calibration dive runs the reversal test on T1: forward at 50% for 1.5 s, a coast of 0.5, 0.3, 0.2 or 0.1 s, then reverse at 50%. The gyro shows when the reverse thrust arrives. A brownout or reset shows as a link fault and aborts the dive. Results go to `measured_reversal_s`. The controller keeps the 0.5 s pause regardless. The runtime must allow the shorter coast for this test only.

### 4.3 In-water calibration dive (CAL_DIVE)

This autonomous sequence runs in the tank. It runs after the bench stages, after a ballast change, and when a periodic check fails. It runs with the default gains from section 3.5, built from the simulator parameters, and the PWM cap `motor.max_percent`, 50% by default.

| # | Test | What it measures | How |
|---|---|---|---|
| 1 | Float test | sign and size of net buoyancy | Thrusters off at mid-depth for 10 s. The down sonar tracks the rise. |
| 2 | Ramp test | net buoyancy b | With attitude hold on, ramp downward force at 0.05 N/s from zero until the down sonar shows descent. |
| 3 | Hover hold | b and r_cb (x, y) | Hold height and level for 30 s. The steady heave and attitude integrator values give the buoyancy force and the horizontal moment offsets. |
| 4 | Tilt hold | vertical offset r_cb,z | Hold pitch at ±5°, then roll at ±5°. At 8° the down beam leaves its 7.5° echo cone. The slope of moment against angle gives B·GM. |
| 5 | Yaw steps | i_eff,z, yaw drag, k_q | ±15°/s rate steps with T1 and T2. Also heave steps at hold, which expose the reaction torque. |
| 6 | Wall-square sweep | heading 0, valid beam angle | Yaw ±40° slowly in front of the front wall. The minimum range gives heading 0. The angle at which echoes drop gives θ_valid. |
| 7 | Heave, surge and sway steps | m_eff, linear and quadratic drag, water_scale | Three 0.3 N steps each way per axis, at least 30 cm from any wall. The fit uses the sonar trajectory. |
| 8 | Roll and pitch doublets | i_eff,x and i_eff,y | Small ±5° doublets. |
| 9 | Verify | gain correctness | Recompute gains and apply a 0.3 N synthetic disturbance through the allocator. Compare the response with the model's prediction. |

The fits for steps 5, 7 and 8 use the model m_eff·v' = F − d_lin·v − d_quad·v|v| + b, solved by least squares on the logged trajectory. The trajectory comes from the sonar and gyro, with velocity from the position filter's smoother. A fit passes when the model reproduces each step response within 20% RMS error.

After the fit, the calibration reports ballast advice. The target is b between 0.4 and 0.8 N at full PWM, or 0.3 and 0.5 N under a PWM cap, with the center of buoyancy directly above the center of gravity. If b is outside that range, or the horizontal offset of r_cb exceeds 5 mm at full PWM or 1.5 mm under a cap, the report states the grams of ballast and the location that fixes it, then refuses to mark `hydro` verified.

Abort rules during CAL_DIVE are stricter than normal: tilt above 25° or any wall closer than 15 cm stops the thrusters and the vehicle floats up.

## 5. Trade-offs

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Where the controller runs | Pi, one process at real-time priority | ESP32 | The IMU, DIR lines and vision all live on the Pi. A 50 Hz loop needs no microcontroller timing. Python keeps the calibration, fitting and control code in one language with tests. Cost: Linux jitter, so the loop checks for overruns. |
| Estimator | Attitude filter plus 9-state linear position filter | 15-state inertial EKF | The ADXL345 cannot dead-reckon position underwater, so the larger filter adds states without adding information. The linear filter is easy to test and to tune. |
| Control law | Cascaded PID with model-based gains and feedforward | LQR or MPC | Gains follow from calibration with no hand tuning. MPC could plan around reversal dead time, which is the strongest reason to revisit. |
| Allocation | Exact inverse with priority scaling, least squares for missing columns | Quadratic program solver | Six thrusters and six axes leave no freedom to optimize. A QP only pays off with more thrusters. |
| Buoyancy | Trimmed 0.4 to 0.8 N positive | Neutral | Prevents vertical thruster reversals and makes every fault surface the vehicle. Cost: about 10% of vertical capacity. |
| Process layout | Separate `controlsd` process with a socket interface | Threads inside `motor_control.py` | Vision CPU load and GUI work cannot stall the control loop. The existing GUI becomes a client. |
| Sonar polling | Keep 100 ms round robin | Poll the down sonar more often | Fewer echo collisions. Height is the most important axis, so section 7 lists faster down polling as the first change if height hold is too slow. |

## 6. Software layout and test plan

New package `raspberry_pi/stabilization/`:

| Module | Job |
|---|---|
| `hal/imu.py` | 100 Hz burst reads, chip health, replaces one-chip-per-call polling |
| `hal/esp32_link.py` | protocol v2 from the earlier branch |
| `hal/direction.py` | DIR lines and the reversal manager |
| `params.py` | load, validate and version `vehicle_params.json` |
| `estimation/attitude.py` | Fusion wrapper, compass gates, interference correction |
| `estimation/position_kf.py` | wall-frame filter with delayed measurements |
| `control/attitude.py`, `control/position.py` | the laws in section 3.5 |
| `control/allocation.py` | B matrix, priorities, thruster masks |
| `control/thrust_map.py` | force to PWM and back |
| `calibration/imu.py`, `calibration/bench.py`, `calibration/dive.py`, `calibration/fit.py` | the stages in section 4 |
| `supervisor.py`, `controlsd.py` | modes, faults, loop timing, socket server, logging |
| `sim/plant.py` | Python port of the simulator dynamics for closed-loop tests |

Tests:

1. Unit tests check that B times its inverse is the identity, priority scaling, thruster masks, and thrust map round trips.
2. Estimator tests feed synthetic IMU and sonar streams with delays, dropouts and hoop echoes.
3. Closed-loop simulation tests run controller against `sim/plant.py` with disturbance steps of 0.5 N and 0.02 N·m, a steady 0.3 N tether pull, ±30% thrust error and ±50% added mass error. The section 1 targets are the pass criteria.
4. Calibration tests run CAL_DIVE against the plant model with known parameters and check that each fit recovers them within 10%.
5. Hardware-in-the-loop tests use the ESP32 and Pi on the bench, propellers removed, to check timing under vision load.
6. Pool tests come in order: attitude only, then height, then all axes, then disturbances by hand and by tether.

A thin websocket bridge can drive the browser simulator from `controlsd` for visual checks. The Python plant model runs the automated tests.

### Delivery phases

1. Cherry-pick protocol v2, Fusion attitude, the reversal scheduler and the IMU fitting tool from `codex/bluerov1-stabilization`. Add `hal/imu.py` at 100 Hz and the logging.
2. IMU calibration. Attitude and height hold on the vertical group only. Float, ramp and hover tests. Ballast to the bias target.
3. Thruster bench rig and lookup tables. Full CAL_DIVE fits and derived gains.
4. Wall-frame position filter, T1, T2 and T6 position loops, disturbance tests.
5. Setpoint socket, vision measurements in the filter, thruster fault reallocation.

## 7. Open questions and what to revisit

Decisions from the team, 2026-12-03, second round:

6. Vehicle mass is not known yet. The dive measures net buoyancy directly from steady thrust, so mass is not needed to fly. Mass only scales the fitted centre of buoyancy offset, and the controller uses the same product.
7. IMU sits near the centre of the vehicle. That puts the compass close to the thruster wiring, so `mag_trusted` defaults to false. The operator places the vehicle facing the front wall at the start, and yaw holds on the gyro. The dive's wall sweep measures any offset.
8. Task: hold one spot. The supervisor runs arm, 2 s delay, 10 s surface calibration, descent at 10 cm/s, hold for a set time, then thrusters off.
9. Runs are short tests. No long-run thrust or buoyancy adaptation yet.
10. Raspberry Pi 4.
11. No bench rig. Thrust uses the default curve, corrected in water.
12. The calibration dive runs once per vehicle build, not every session.

Decisions from the team, 2026-12-03, first round:

1. Reversal time: the bench calibration measures how fast the H-bridges can reverse. The implementation assumes 0.5 s.
2. Battery voltage: no sensor will be added. The online thrust scale estimate is required.
3. SEN0598 beam width: unknown. Step 6 of CAL_DIVE measures it. Until then the filter uses the simulator's 7.5° half-angle.
4. Start: Wi-Fi command at the surface, then a 5 s delay.
5. Vision work: committed on `claude/underwater-vision-implementation`. This branch includes it up to `2749f75`.

Revisit as the system grows:

- Move the DIR lines to the ESP32. Free GPIOs exist, and the firmware could then run reversal and watchdog shutdown together without depending on the Pi.
- Poll the down sonar twice per round, if height hold is too slow at 3.3 Hz.
- Replace the position PD with MPC once reversal behavior and thrust maps are measured.
- Use vision hoop pose as the main horizontal reference when the vehicle is away from the walls.
- Add online estimation of the thrust scale and net buoyancy across a long run, as battery voltage falls and the hull absorbs water.

## 8. Implementation status

Code lives in `raspberry_pi/stabilization/`. It runs on the Pi 4 with numpy, smbus2 and gpiozero. Tests: `test_stabilization`, `test_stabilization_calibration`, `test_identify_motors`, `test_calibrate_imu` and `test_runtime`, about 20 s together.

| Module | Contents |
|---|---|
| `params.py` | defaults from the simulator, load and save of `vehicle_params.json`, verification gate |
| `allocation.py` | B matrix, thrust maps, reversal guard, priority allocator, Pi motor order |
| `estimation.py` | Mahony attitude filter with compass gates, 9-state wall-frame position filter |
| `control.py` | `Stabilizer`: attitude and position control, restoring feedforward, allocation and output |
| `supervisor.py` | run modes and abort rules for a hold-one-spot run |
| `plant.py` | Python plant and a harness that runs at the real sensor rates |
| `identify_motors.py` | guided check of which Pi motor drives which thruster, and its direction |
| `calibrate_imu.py` | IMU stage, held by hand: gyro bias, six rough poses, three level holds, gyro axis check |
| `calibration/imu.py` | gyro, accelerometer from poses at any angle, body rotation, compass ellipsoid and thruster interference fits |
| `calibration/fit.py` | in-water fits and ballast advice |
| `calibration/dive.py` | the calibration dive |
| `runtime/hal.py` | fast IMU reads, ESP32 transaction with status v1 and v2, DIR and PWM output with its own reversal lock |
| `runtime/command_server.py` | arm, abort, stop and status over TCP port 5005 |
| `runtime/controlsd.py` | the control process: 100 Hz IMU, 50 Hz control and ESP32, JSONL log, hold or dive mode |

The ESP32 firmware `src/six_motor_i2c.cpp` sends status v2: 32 bytes, with a sequence number and age for each sonar reading. The Pi still accepts v1 firmware, but then assumes every reading is 0.15 s old and spots a new one only when its value changes or 0.3 s pass.

### 8.1 Running it on the vehicle

Stop any other program that uses the I2C bus or the DIR pins first, such as `motor_control.py`. The IMU step updates its parameters file in place. The motor map and the dive write a new file and never overwrite one.

Every motor runs at 50% PWM at most. The controller plans within `motor.max_percent` in the parameters file, and the output layer clamps every command to it. `identify_motors.py` accepts 10 to 50%. Thrust grows with the square of PWM above the 8% deadband, so 50% PWM gives about a fifth of full force: 0.42 N per thruster if the 2 N full-thrust estimate is right. That leaves little for trim, so before the dive, ballast the vehicle by hand to float level and only just positive. If the dive cannot hold the vehicle level and descend, it stops after 30 s at the surface with "vertical thrusters at the 50% motor limit". Raise `max_percent` in the parameters file to allow more.

1. Flash the ESP32: `pio run -e six-motor-i2c -t upload`.
2. Motor map, propellers in water or clear of hands: `python3 -m raspberry_pi.stabilization.identify_motors --output motors.json`, then `--verify motors.json`.
   After a rewiring, the window `python3 -m raspberry_pi.stabilization.motor_map_gui` does the same on the Pi's desktop. Run it in the folder that holds `motors.json`, `imu.json` and `vehicle.json`. Each Pi motor row spins that motor + or - alone; pick the thruster that ran and where its jet went. Once the check panel shows no problems, each thruster's Test button spins it through the new map, and Save map writes `motor.pi_motor`, `motor.polarity` and `motor.map_verified` into every ticked file. The other sections stay as they were, so the IMU calibration and dive results carry over. Where a thruster's polarity changes, Save also negates its column in `imu.mag_motor_comp`. Each file is first copied to `<name>.before-remap-<date>-<time>`.
   The map found on the vehicle on 2026-12-04, by spinning one Pi motor at a time and noting which thruster ran:

   | Pi motor (motor_control.py) | Thruster | DIR GPIO (header pin) |
   | --- | --- | --- |
   | 1 | T5 aft vertical | GPIO6 (31) |
   | 2 | T3 front starboard vertical | GPIO5 (29) |
   | 3 | T6 sideways | GPIO11 (23) |
   | 4 | T1 starboard surge | GPIO26 (37) |
   | 5 | T2 port surge | GPIO19 (35) |
   | 6 | T4 front port vertical | GPIO13 (33) |

   In the parameters file the thruster column is `motor.pi_motor: [4, 5, 2, 6, 1, 3]`, listed for T1 to T6. The DIR column is `DIRECTION_PINS = (6, 5, 11, 26, 19, 13)` in `raspberry_pi/motor_control.py`, listed for Pi motors 1 to 6. The DIR wires do not follow the PWM channels, so each Pi motor's pin is the one found to reverse its thruster, on 2026-12-04. To check it again, run `python3 -m raspberry_pi.dir_pin_test` and type `f`. It spins each thruster with every pin LOW, then with one pin HIGH at a time, asks whether the airflow reversed, and prints the `DIRECTION_PINS` line to use. With these pins, `motor.polarity: [-1, 1, -1, 1, -1, 1]` for T1 to T6 drives every thruster the right way. On 2026-12-04 T5 was set to 1, which ran it backwards: commands to lift the stern pushed it down, so the tilt hold pinned the vehicle nose up and the 2026-12-07 height hold drove it to the floor. `vertical_check.json` showed T5 blowing water up on a lift command, and T5 was changed to -1 on 2026-12-07. After any rewiring, run the identification or `--verify` to set `motor.polarity` again.
3. Sonar map. `sonar.esp32_sensor` in the parameters file names the ESP32 sensor, **Ultrasonic 1** to **3** in the motor GUI, for the front, left and down sonar, in that order. The default is `[1, 3, 2]`: S2 faced down in the 2026-12-07 tank runs. With the vehicle in water, run `motor_control.py --gui`, block each sonar in turn by hand, and note which reading changes. Edit the list in `motors.json` if it differs. Then, during step 6, `status` reports `sonar_m` as front, left and down; check that the values match the tank.
4. IMU, on land with the IMU mounted: `cp motors.json imu.json`, then `python3 -m raspberry_pi.stabilization.calibrate_imu --params imu.json`. It replaces the imu section of that file in place, so run the same command again to redo it. A failed run writes nothing and keeps the previous calibration. If level moves more than 0.5 degrees after a calibration dive, the tool marks the dive's results unverified, and the dive must run again. You can hold the vehicle by hand. Each capture waits until it has been steady for 2 s. The six poses, such as upside down and nose up, only need to be within about 10 degrees. The level pose is the exception. The controller holds whatever is captured as level, and the dive would read a tilt here as a buoyancy offset. So the tool takes level three times, averages them, and requires them to agree within 1.5 degrees. Check each level hold with a bubble level or a phone level app on a flat part of the frame. In the last step, tip the nose up about 90 degrees within 1 s and hold it until the tool says done. The tool compares the gyro's angle with the accelerometer's, so the exact angle does not matter, but it must be at least 45 degrees.
5. Bench timing with thrusters off, best with the vehicle floating in the tank so the sonars read: start `python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode dive --dive-output x.json --dry-run --log dry.jsonl &`, then run `python3 -m raspberry_pi.stabilization.runtime.check_dry_run`. The checker arms it, reads `status` every second for a minute, sends `stop`, and grades loop overruns, IMU sample age, ESP32 acknowledgements, firmware version and sonar. Add `--allow-unverified` to controlsd before the IMU is calibrated. The mission aborts within a minute because nothing levels or lowers the vehicle; that is expected.
6. Calibration dive in the tank: `python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode dive --dive-output vehicle.json --log dive.jsonl`. Float the vehicle 1 m from the front wall and 0.45 m from the left wall. From a laptop on the same Wi-Fi, `nc <pi-address> 5005`, then type `arm`. The program prints the report and writes `vehicle.json`. Fix the ballast if the report says so and repeat this step.
7. Hold: `python3 -m raspberry_pi.stabilization.runtime.controlsd --params vehicle.json --hold-height 0.40 --hold-seconds 60 --log hold.jsonl`, then `arm`.

After `arm`, the vehicle waits 5 s, measures gyro bias for 10 s while floating, levels itself, descends at 10 cm/s once the down sonar sees the floor, and holds. `abort` and `stop` work at any time while the link is up and need no token. `--token` makes `arm` require one. Any fault stops the thrusters and the vehicle floats up. `--realtime` needs root and gives the loop real-time priority, which helps when vision runs on the same Pi.

**Without sonar.** Until the sonars give readings, run the hold with `--no-sonar`:

    python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --no-sonar --hold-seconds 60

It needs only the IMU calibration and the motor map. After the surface calibration it goes straight to HOLD and keeps roll, pitch and heading. It does not hold position or depth, and it skips the sonar checks; it does not abort on tilt either: not past 30 deg, and not on the stall check. The IMU, ESP32, overrun and leak checks still abort. It does not cancel buoyancy, so a positively buoyant vehicle stays at the surface. `--push-down N` adds a fixed downward force of up to 1 N. For a vehicle that sinks, `--push-up N` adds a fixed upward force of up to 1.4 N. Holding level keeps priority over either push. Neither holds depth, because nothing measures it: the vehicle still rises or sinks by the difference between the push and its net buoyancy. The calibration dive cannot run without sonar. Without the dive, the buoyancy torque feedforward uses the default hydro values, and the attitude integral removes the remaining offset. This mode passed a dry run on the Pi on 2026-12-03: overruns 0, worst IMU age 4.6 ms, no link misses, HOLD then DONE.

**Bench test, out of water.** To check that the thrusters push the right way, set the vehicle on a table and run:

    python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode bench --hold-seconds 120

Arm it, let go, and leave it still for the 2 s start delay and the 5 s still period. If it moves during the still period, the still period starts again. After that it holds the attitude it rests at, which need not be level. Tilting or turning it by hand drives the thrusters against the movement, and putting it back stops them. The push grows with the tilt, up to about 10 degrees, and with how fast it moves. It does not grow while a tilt is held, because bench mode has no integral. Tilts under 2 degrees give no push. It never aborts on tilt or stall; `stop` or `abort` ends it.

**Height hold on the down sonar and IMU.** For a balanced, neutrally buoyant vehicle, with no link in the water:

    python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode height \
        --hold-seconds 120 --start-delay 10 --auto-arm --detach

It needs only the IMU calibration and the motor map. `--auto-arm` starts it without a command. `--detach` keeps it running after the link drops. It then waits `--start-delay` seconds to go in the water, takes 5 s still for the gyro bias, and holds for `--hold-seconds`. Then it stops with all thrusters off and exits. It always logs to `logs/height-<time>.jsonl`.

`--down-sensor` gives the ESP32 sensor number, 1-3, of the sonar that faces down, for this run only. Take it from the `sonar_check` report. Without it, `sonar.esp32_sensor` in the parameters decides. Its default is `[1, 3, 2]`: S2 down, from the 2026-12-07 `find_down` run, and S3 as the left sonar, not yet confirmed.

It starts from the median of the down readings in the still period, when the thrusters are off. Without any, it waits for two readings that agree within 10 cm. Without `--hold-height` it holds that starting height, at least 15 cm, through every restart. With it, the target moves from the start to that many metres above the floor at 10 cm/s.

Only the vertical thrusters T3, T4 and T5 run. They hold roll and pitch, and a PID loop sets their combined vertical push. They cannot turn the vehicle, so heading drifts.

The height estimate runs on the accelerometer every control step, at 50 Hz. Each down sonar reading, tilt-corrected (range times the cosine of roll and pitch), pulls it back. Height, vertical speed and the accelerometer's vertical bias are each corrected by a fixed share of the difference. The difference is taken against the estimate when the reading was measured, so the reading's age does not matter. The PID's D term uses the estimated speed, not differences between sonar readings.

A reading more than 15 cm from the estimate is dropped. The limit grows by 10 cm for each second since the last accepted reading, up to 1 m. If three dropped readings in a row agree within 15 cm, the floor itself has moved, and the estimate restarts at the new height.

With no accepted reading, it carries on in stages:
- under 2 s: the estimate runs on the IMU, and nothing else changes;
- 2 to 10 s: no height correction, because the IMU height drifts too fast under thrust (40 cm in 6 s on 2026-12-07). The push is the learned buoyancy push plus damping of the IMU vertical speed, which leaks to zero over 2 s;
- over 10 s: no height control, only level and the learned buoyancy push.

When readings return after 10 s, two that agree within 10 cm restart the estimate at the sonar height, and the target eases from there back to the goal at 10 cm/s. The sonar never aborts the hold. The IMU, ESP32, overrun and leak checks do.

The PID loop:

- P: `--height-kp`, default 2.5 N per metre of height error.
- I: `--height-ki`, default 0.3 N per metre-second. The integral is the push that cancels buoyancy. It starts at `--buoyancy`, default 0 N for the neutral vehicle, and stays within 0.8 N, or within the `--buoyancy` value if that is larger. The cap was 0.3 N until the 2026-12-07 run reached it while still sinking. It stops growing while the push is at a limit.
- D: `--height-kd`, default 2.0 N per m/s of estimated vertical speed.

The push is limited to 1.4 N up and 1 N down, and holding level keeps priority over it. The log has:
- `height_m`, `height_target_m` and `height_velocity_m_s`;
- `height_stage`: waiting, sonar, imu only or level only;
- `sonar_height_m` and `sonar_accepted` for each reading;
- `accel_bias_m_s2`, `vertical_push_N` (upward), `buoyancy_estimate_N` and `pid_N`;
- `height_counts`, with readings accepted, rejected and restarts.

Checked on the Mac against a scripted IMU and sonar, with no physics. The script included a 20 cm rise, a 5 cm bob, a 0.02 g bias, one bad reading, a 4 s and a 13 s dropout, and a 30 cm floor drop. The estimate stayed within 0.4 cm (median) while the sonar worked and within 14 cm through the 4 s gap. The bad reading was dropped. The floor drop restarted the estimate. The push was always toward the target. How well the thrusters hold height is untested until the tank.

Before 2026-12-07, `--mode height` used the down sonar alone: speed from differences between readings, buoyancy starting at `hydro.net_buoyancy_N`, and an abort after 2 s with no reading. That class, `HeightHold`, is still in `supervisor.py` but no option starts it.

Tank runs on 2026-12-07, down sonar S2 (ESP32 sensor 2), S3 facing a side, S1 never replying:
- First run: drove to the floor. T5 ran backwards (polarity 1, now -1), and `--down-sensor 3` read a wall 6 cm away.
- Second run: T5 fixed, all thruster effects the right sign. It sank from about 1.0 m to 0.6 m in 30 s. S2 gave 27 valid readings in 45 s and none from 12 s to 24.6 s, with the thrusters off for part of that; S3 kept reading. The hold waited 10 s for a first reading, took a 2.34 m reading among 0.80 m ones as its start, and pushed on an IMU height that fell 45 cm in 6 s while the sonar showed 11 cm. Roll levelling took most of the thrust: T4 gave about a quarter of T3's roll effect per newton, so T3 pushed down, and T3-T5 together gave 0.35 N of lift at the 50% cap against 1.0-1.4 N asked. The buoyancy integral reached its 0.3 N cap. The start from still readings, the two-reading confirmation, damping only when blind, the 0.8 N cap and the fixed goal came from this run; replaying its log through the new code starts at 1.01 m, ignores the 2.34 m reading and pushes up as it sinks.

**Height hold without sonar.** Add `--no-sonar` to the height hold to run it on the IMU alone:

    python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode height --no-sonar --buoyancy -0.6 --hold-seconds 60 --log imu-height.jsonl

It uses the same PID, gains and options on T3, T4 and T5, and holds the depth where the hold starts; `--hold-height` is ignored. Nothing measures height, so the accelerometer stands in. The still period's reading counts as zero vertical acceleration. The vertical acceleration integrates to a vertical speed, which leaks back to zero with a 3 s time constant, and that speed integrates to a height change, which leaks back with a 20 s time constant. The leaks stop accelerometer bias from running away, so the vehicle resists rising and sinking, but the depth it holds drifts slowly. `height_m` in `status` is that estimated change, not a measurement. Only the IMU, ESP32, overrun and leak checks abort it.

**Tilt hold, in water, no sonar.** To hold only roll and pitch level:

    python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode tilt --hold-seconds 60 --log tilt.jsonl

Hold the vehicle level and still through the 2 s start delay and the 5 s still period, and let go when it prints HOLD. Only T3, T4 and T5 run, and only to level the vehicle: their pushes cancel, so they add no net up or down force, and the vehicle rises or sinks by its own buoyancy. Heading is not held. Tilt never aborts it; the IMU, ESP32, overrun and leak checks do. Tilt mode caps the motors at 80% PWM instead of 50%, because the vertical thrusters needed more to level the vehicle by hand; `--max-percent` sets another cap for any mode. It runs the attitude loop at 3 rad/s and clips the tilt error at 19 degrees, so the thrusters reach about 73% at 20 to 30 degrees of tilt. At the gentler 2.5 rad/s and 12 degree clip they stayed under 50% even with the 80% cap.

Every tilt run saves a log to `logs/tilt-<date>-<time>.jsonl` unless `--log` names another file. It prints nothing while it runs, apart from the mode changes. `tilt_view` turns the log into one line per 0.5 s. Each line gives roll and pitch, the turn rates, and for T3, T4 and T5 the way each should blow the water, the percent sent and the DIR level on its pin, then what the tilt needs: for example `nose up: push front down, back up`. Compare each line with what the thrusters did. To read a saved run:

    python3 -m raspberry_pi.stabilization.runtime.tilt_view logs/tilt-20261204-161500.jsonl

`--every 0.25` prints more often and `--all` includes the start delay and still period. Every control step in every mode also logs the corrected gyro (`gyro_dps`) and accelerometer (`accel_g`) readings, the attitude error the controller acts on (`att_error_deg`), the torque it asks for (`torque_Nm`), each thruster's force (`forces_N`, thruster order), the percent sent in thruster order (`thruster_sent_pct`) and the DIR pin levels in Pi motor order (`dir_high`). `--live` prints the same lines while any mode runs.

On the Pi on 2026-12-04, a 12 degree nose-up tilt gave T3 and T4 0.05 N each pushing the front down and T5 0.11 N pushing the back up, with zero net vertical force.

**Attitude gains at the 50% cap.** With `--no-sonar`, `--mode tilt` and `--mode height`, the attitude loop runs at 2.5 rad/s instead of 3, about 70% of the tilt gain, and its integral adds at most 0.15 Nm in roll and pitch. The full gains held the thrusters at the cap from a few degrees of tilt. 1.5 rad/s, tried first, left them at 23 to 42% and too weak to level the vehicle. `--attitude-bandwidth` sets another value; the tilt gain grows with its square. A vehicle that still sits several degrees off level with the thrusters near the cap is out of trim: move ballast until it floats level.

**Stabilization window.** On the Pi's desktop:

    python3 -m raspberry_pi.stabilization.runtime.stab_gui

Pick a mode and press Start / restart, which runs controlsd again in that mode with the current thrust factors and logs every step to `logs/<mode>-<date>-<time>.jsonl`. The modes are tilt, height without sonar, height with sonar, attitude hold without sonar, bench, and manual. Seconds is how long HOLD lasts, or how long each manual run lasts. Max % blank uses 80 in tilt mode and 50 in the others. Buoyancy applies to the height modes. Arm starts a run and Abort turns the thrusters off. After an abort, press Start / restart again, because a run cannot be armed again after an abort.

The window shows the mode, roll, pitch and heading, and for each thruster its thrust factor, its manual percent, the force asked for and the percent sent. Each thrust factor slider sets that thruster's `motor.water_scale` from 0.2 to 2.0 as soon as you let go, while the PID loop runs. A lower factor tells the controller the thruster is weaker, so it sends it more PWM. Save thrust factors writes them to `imu.json` and `motors.json`, keeping `*.before-scale-gui` backups.

**Manual mode.** No control loop: each thruster runs at its manual slider's percent for the seconds given, each time you press Run manual, then stops. Positive lifts the vehicle for T3, T4 and T5 (water blown down), pushes forward for T1 and T2, and pushes to starboard for T6, with polarity and the motor map applied. At most three thrusters run; the largest settings win. The cap applies too. It needs only the motor map, not the IMU calibration. A run can be repeated after it finishes or after an abort. Zero manual % sets every slider to 0. On the command port the same is `set N P`, `seconds S` and `arm`: `set 5 -30` runs T5 at 30% pushing down.

`--mode manual` starts the window in manual mode. `--connect <pi-address>` attaches to a controlsd already running on the Pi; Start is off then. Over the command port, `scale N V` does what a thrust factor slider does: `scale 4 0.7` sets T4 to 0.7.

**Autonomous test sequences.** The Wi-Fi link drops once the vehicle is in the water, so every in-water test runs on its own. `--mode sequence` reads a list of steps from a JSON file and runs them on a timer. It arms itself at start. `--detach` keeps it running after the ssh session dies; its printed output goes to `logs/<log name>.out`. Start it on the dock:

```
python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode sequence \
    --sequence raspberry_pi/stabilization/sequences/tilt_tuning.json --detach
```

It prints the process id and the log path, then returns. The run then goes through these stages:

1. A 10 s countdown (`start_delay_s`) to put the vehicle in the water and let go.
2. Settling with the thrusters off. It waits until the gyro is still, up to 10 s, then measures the gyro bias over `still_s`. Floating at the surface the vehicle bobs at 3-4 deg/s, which never counts as still, so expect the full 10 s.
3. The steps, each logged under its number in the `step` field.
4. DONE with all thrusters off, and controlsd exits.

Only a stale IMU or a failed ESP32 link stops a run early. Tilt never stops it. To stop a run from the dock, use `kill -INT <pid>` with the printed id.

Two sequence files are in `raspberry_pi/stabilization/sequences/`:

| File | Length after the countdown | What it does |
|---|---|---|
| `tilt_tuning.json` | about 2 min 15 s | 15 s with the thrusters off, to log the trim. Then tilt hold on T3-T5 at bandwidths 1.5, 2.0, 2.5, 3.0 and 4.0 rad/s, 20 s each, 80% cap, 19 deg clip. Each hold has a nose-up kick at 7 s and a roll kick at 14 s, to log the recovery. Each kick is 0.6 s with every thruster at zero, then 0.5 s of push: 0.15 N up on T3 and T4 with 0.3 N down on T5 for pitch, and 0.2 N up on T3 with 0.2 N down on T4 for roll. Neither gives net lift. |
| `pulse_calibration.json` | about 1 min 40 s | Each thruster alone for 0.6 s at +30, -30, +60 and -60%, with 3 s to settle between, to log how hard each one turns the vehicle. |
| `dof_check.json` | about 1 min 30 s | Moves along and about every axis the thrusters reach, each as an equal and opposite pair with 4 s to coast after each push. Heave: level hold and 0.3 N down, then up, 4 s each. Surge: T1 and T2 0.15 N each, 3 s. Sway: T6 0.2 N, 3 s. Yaw: T1 and T2 0.1 N opposite, 2 s. Pitch: T3 and T4 0.1 N against T5 0.2 N, 1 s. Roll: T3 and T4 0.15 N opposite, 1 s. Only the heave pair gives net lift. Ends with a 6 s push up to the surface. The report gives the sonar change for each move and the turn rate for each turn, and says whether it went the right way. |
| `find_down.json` | about 1 min | Starts at the surface. 3 s with the thrusters off, then three cycles of: hold level on T3-T5 and push down 0.3 N for 4 s, coast 3 s, push up 0.3 N for 4 s, coast 3 s. Each push moves the vehicle about 20 to 30 cm. Ends with a 6 s push up of 0.2 N and 5 s off. Only the down sonar's range follows the pushes, so the report names it. Uses the `heave` step: `lift_N` in newtons, positive up. |
| `sonar_check.json` | about 2 min 40 s | 60 s with the thrusters off, then 2 s pushes forward, back, starboard, port, up and down with 5 s to coast after each, then a 30 s tilt hold with kicks and 20 s off. The pushes come in equal and opposite pairs: 0.2 N forward and back, 0.12 N to each side, 0.15 N up and down. Logs how the three sonars behave and which one faces which way. Lower the pushes in a small tank. |

Step types are `still` (thrusters off), `tilt` (level hold with `bandwidth`, `tilt_clip_deg`, `integral`, `integral_Nm`, `thrusters` and `kicks`), `heave` (the same level hold plus a steady vertical force `lift_N`, positive up) and `manual` (set thrusters). `raspberry_pi/stabilization/sequence.py` lists every field. Manual steps and kicks take `pct` (percent PWM) or `N` (newtons). Both use each thruster's positive force: T3-T5 lift the vehicle, T1 and T2 push forward, T6 pushes to starboard. `N` goes through each thruster's thrust curve, polarity, thrust factor and weaker reverse, so opposite forces cancel. At most 3 thrusters run at once.

The vehicle is neutrally buoyant since 2026-12-07, so any net up or down push keeps it moving. The kicks and paired pushes are set in newtons for that reason. The old percent kicks gave about 0.1 N of net lift each, because reverse thrust is weaker. The pulse test stays in percents, since it measures the effect per percent; each + pulse is followed by its - pulse, and the pairs leave about 0.25 N s of net downward impulse over the run.

A kick against the hold reverses most of T3-T5, and the output layer holds a reversing thruster at zero for `motor.reversal_s`, 0.5 s. Before 2026-12-07 the kicks had no lead, so a 0.5 s pitch kick against a nose-down hold sent nothing at all. Each kick now holds every thruster at zero for `kick_lead_s`, 0.6 s, first.

Neutral buoyancy also means T3-T5 carry no steady load, so small roll and pitch corrections swing them through zero, and each crossing costs the 0.5 s pause (see 3.2). If `tilt_tuning` shows shaking at every gain, that is the likely cause.

After the run, read the log:

```
python3 -m raspberry_pi.stabilization.runtime.sequence_report logs/seq-tilt_tuning-<time>.jsonl
```

The report finds the sequence file from the log name. For still steps it gives the mean roll and pitch with the thrusters off, and says which way to move weight when the vehicle rests more than 5 deg off level. For tilt steps it gives the RMS and largest tilt with the kicks left out, the RMS roll and pitch rate, the mean T3-T5 percent, the share of time at the cap, and for each kick the tilt reached, the time to come back within 3 deg and the overshoot. It then names the bandwidth with the lowest RMS tilt among those that did not shake, to pass as `--attitude-bandwidth`. For manual pulses it gives a table of roll, pitch and yaw acceleration per percent for each thruster, and the T4 thrust factor that would match T3.

Run `pulse_calibration` first if the trim is unknown. Its still step shows the trim, and a vehicle resting 20 deg nose up needs ballast moved before a gain can level it.

**Sonar readings.** Every controlsd run logs each new sonar reading in `sonar_raw`, by ESP32 sensor number, so nothing depends on `sonar.esp32_sensor` being right. Each entry is `[sensor 1-3, state, mm, age s, sequence]`. The state is 1 valid, 2 no echo (out of 20-3000 mm), or 3 no reply (no UART answer in 60 ms). `sonar_counts` keeps running totals per sensor:
- `missed`: readings the Pi never saw, from gaps in the sequence number.
- `bad_block`: corrupt status blocks.
- `stale_polls`: polls when a sensor had no reading for over 2.5 s.

The sequence report ends with a sonar table for each sensor: readings per second, share valid, no echo and no reply, median, smallest and largest range, noise, age, the longest gap, and each dropout. A dropout is over 1 s with no valid reading. The report also says when a sensor's valid share drops with the thrusters running. For `sonar_check` and `find_down` it adds the range change of each sensor after each push, averaged over repeats, and the `sonar.esp32_sensor` value that matches: front shortens on the forward push, left lengthens on the starboard push, down lengthens on the up push and shortens on the down push. When the run has up and down pushes it names the down sonar, says how far its score is ahead of the next sensor's, and gives the `--down-sensor` value. For each turn push in `dof_check` it gives the change in turn rate on that axis, from the second before the push to the push's second half, and says right way, WRONG WAY or too small to tell (under 3 deg/s).

To check the sensors on the dock or in the tank with the thrusters off:

```
python3 -m raspberry_pi.stabilization.runtime.sonar_log
```

It prints each sensor's latest reading twice a second, so a hand held in front of one sensor shows on its line. It logs to `logs/sonar-<time>.jsonl`, which `sequence_report` reads. `--seconds 300 --detach` runs it unattended in the tank.

**A weak thruster.** `motor.water_scale` in the parameters file lists each thruster's thrust relative to the estimate, T1 to T6. The controller divides the force it wants by that value, so a lower value sends that thruster more PWM. On 2026-12-04 T4 pushed less than T3, so T4 is set to 0.75 in `motors.json` and `imu.json` on the Pi. If T4 still looks weaker, lower it further; if it looks stronger, raise it.

**A thruster stronger one way.** `motor.reverse_scale` gives each thruster's reverse thrust relative to the model, on top of `reverse_ratio` and `water_scale`, and leaves forward thrust alone. A value above 1 sends less PWM in reverse. T6 sits 6.5 cm below the centre, so a sideways push also rolls the vehicle. In the 2026-12-07 `dof_check` run, T6's port push, its reverse, rolled the vehicle at 25 deg/s² against 17 deg/s² for the same starboard push. The default for T6 is therefore 1.47, so a 0.2 N port push sends 34.8% instead of 40.5%. A params file without the key takes the default.

**Tank edge run.** `--mode edges` moves the vehicle to the floor, the front wall and the left wall of the tank, then brings it back up, with no link. It assumes the vehicle is balanced and neutrally buoyant, and that it starts pointing at the front wall: the heading at the start is taken as square to the walls. It never drives back or to starboard on purpose.

```
python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode edges --detach
```

`--sonar-map` gives the ESP32 sensor numbers of the front, left and down sonars, as `sonar_check` and `find_down` report them. On 2026-12-07 S2 faced down, S3 faced a side and S1 never replied, so `1,3,2` is the best guess; the forward leg times out while S1 is silent. The run has these legs:

1. A 10 s countdown to put the vehicle in the water, then settling with the thrusters off.
2. ACQUIRE: it holds level and heading until each sonar its legs use, and the down sonar, has a fix, up to 3 s, and logs the first readings next to the expected 7 ft, 3 ft and 3 ft (`--front-wall`, `--left-wall`, `--floor`, in feet).
3. DOWN to `--floor-standoff` from the down sonar to the floor, default 0.25 m.
4. FORWARD to `--front-standoff` from the front sonar to the front wall, default 0.30 m, holding the depth.
5. LEFT to `--left-standoff` from the left sonar to the left wall, default 0.30 m, holding depth and the front distance.
6. CORNER: it holds all three for 10 s.
7. SURFACE: it lets go of front and left and rises to the starting depth.
8. DONE: thrusters off, and controlsd exits.

`--legs` changes the order or leaves legs out, for example `--legs down,forward`. Each target moves at `--speed`, default 0.05 m/s (about 2 inches a second), 0.01 to 0.10. The leg passes that speed to the controller, which damps the difference between the vehicle's speed and the target's and feeds forward the drag at the target's speed. It pushes at most 0.8 N forward, 0.6 N sideways and 0.8 N up or down. At 0.05 m/s the legs take about 13 s down, 37 s forward, 12 s left and 13 s up. The first version, on 2026-12-07, also set the controller's speed limit to `--speed`. That clipped the position error to 5 cm, so the push stayed near 0.1 N and the vehicle held in place; the limit now stays at 0.10 m/s. A leg ends when the vehicle is within 5 cm of its goal and slower than 1.5 cm/s for 2 s. It also ends when its time runs out, the distance at that speed plus 30 s, and the axis is then held where the vehicle got to.

It uses the Stabilizer's position control. The position filter predicts motion from the thrust each thruster gave, through its thrust curve and the hydro mass and drag values, and corrects it with the three sonars. The filter's disturbance state takes up what that model misses. The motion model uses 0 N of buoyancy for this run unless `--buoyancy` gives another value. The attitude loop runs at 2.5 rad/s. An axis with no accepted sonar reading for 3 s gets no position force and its target stops, so the vehicle never pushes toward a wall it cannot see.

T1 and T2, forward and back, may run to 90% PWM (`motor.thruster_max_percent`, since 2026-12-10); the others keep `motor.max_percent` (50%), and `--max-percent N` caps all six at N. All six thrusters may run at once (`control.max_active_thrusters`, 6 since 2026-12-09); `--max-active N` caps a run at N, and level comes first. A horizontal leg can pause while T3-T5 level the vehicle.

After the run:

```
python3 -m raspberry_pi.stabilization.runtime.sequence_report logs/edges-<time>.jsonl
```

The report gives a line per leg: its time, each sonar's range at its start and end, and the peak thruster percent. It adds the position spread in the corner hold, the time each axis had no sonar fix, and the sonar section.

**Camera recording in every run.** `controlsd` records the AI camera for every run, in every mode, unless `--no-vision` is given. Nothing else changes in the command:

    python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode sequence \
        --sequence raspberry_pi/stabilization/sequences/dof_check.json --detach

Next to the run's log, for example `logs/seq-dof_check-<time>.jsonl`, it writes three files:

- `...-vision.mp4`: the camera view with the statue boxes, the masks and the hoop rims drawn on it, each frame's time, and, in yellow at the top left, the phase `controlsd` was in at that frame, such as `SCAN sweep left to 45 deg` or `APPROACH forward`. `controlsd` writes the phase to a small file in the temp folder whenever it changes, and the camera runner reads it every frame.
- `...-vision.jsonl`: one line per frame with the detections, statue tracks, hoop state and timings. Its `t_mono` field is `time.monotonic()`, the same clock as the run log's `t`, so a frame and a control step at the same time have the same value.
- `...-vision.out`: the runner's messages, such as the frame rate each second and any camera error.

`controlsd` starts `raspberry_pi/run_imx500_seg.sh` as a separate process, then waits for frames that carry the model's output before it opens the ESP32 link or arms. The segmentation network runs on the IMX500 chip, and the Pi runs the statue rules and the hoop tracker at `nice` 10, below the control loop. The network takes about 45 s to load the first time after boot. If no such frame arrives within `--camera-timeout` seconds, 300 by default, or the camera fails, `controlsd` stops with "camera not ready" and the motors never start. `--no-vision` runs without the camera. Vision never sends a motor command. When the run ends, `controlsd` turns the thrusters off first, then stops the runner, which closes the video. If `controlsd` is killed outright, the runner notices within one frame that `controlsd` has ended and stops itself.

With `--detach`, the command stays in the terminal and shows the start: the camera loading, "Camera ready", the countdown, then `>>> CAMERA RECORDING: put the vehicle in the water now. The run continues on its own. <<<`. Put the vehicle in the water at that line; the countdown is the sequence's `start_delay_s`, 10 s. The command then returns, and the run goes on with no link. If the camera does not come up, the command prints why and returns, and nothing ran. Ctrl-C there only stops the watching.

`--vision-no-hoop` records statues only and leaves out the hoop tracker, which uses the most Pi CPU. Check `overruns` in the run log the first time vision runs alongside a sequence; `--realtime` gives the control loop priority over vision if it overruns. The model is `hoop_seg_v2` in `testudo_training/runs/hoop_seg_v2_imx/best_imx_model/`: the 32-mask-map `underwater_seg_trial` model fine-tuned on hoop frames from the 2026-12-08 tank runs (`testudo_training/HOOP_RETRAIN.md`). On its validation images it finds the hoop opening in 14 of 27 against 2 for the old model. To go back to the old model, set `IMX500_SEG_MODEL_DIR` to `$PWD/testudo_training/runs/underwater_seg_trial_imx/best_imx_model` before the command. To use the 8-mask-map model, set `IMX500_SEG_MODEL_DIR` to `$PWD/testudo_training/runs/underwater_seg_trial_m8_imx/best_imx_model` before the command.

**Time limit for any run.** `--max-seconds N` stops the run N seconds after the camera is ready and the countdown starts, in any mode. The count includes the countdown and the still period, not the camera loading. The thrusters turn off and the video closes, the same as at a normal end. A sequence that finishes first ends as usual. For example, `--max-seconds 60` cuts `dof_check`, about 105 s, after its first minute. `--hold-seconds` stays the hold length in the hold, height, tilt, bench, manual and statue modes; sequences ignore it.

**Find and pass through the hoop.** `--mode hoop` steers the way the statue mode does: on where the hoop sits in the image and how big it looks, with the same gyro rate loop, heave bursts and pulses. It never needs the hoop's position in metres, and the cylinder pose solver is no longer in the loop. The camera runner sends a 2D hoop target with every frame (`raspberry_pi/underwater_vision/hoop_target.py`): the opening's centre, the outline's size, and the parallax between the near rim (the outline) and the far rim (the opening's edge). Any one hoop mask at score 0.25 or more starts a target (`--hoop-conf` on the runner), and the hole inside the ring of band masks stands in for a missing opening mask. Put the vehicle in the water roughly facing the hoop. Start it with `--yaw-sign -1` if T1 and T2 still turn it the wrong way, as they did in both hoop runs on 2026-12-08.

```sh
python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode hoop --yaw-sign -1 --detach
```

After the still period the phases are:

1. DESCEND: 0.35 N down on T3-T5 for `--descend-seconds` (4 s). The hoop stands on the floor, its opening centre about 0.15 m up. There are no lift bursts in this mode.
2. SCAN: look ahead 4 s along the launch heading, then one sweep of +-40 deg around it, about 35 s. With 53 deg of view that covers +-66 deg.
3. BACK_UP: a sweep that saw nothing reverses 0.35 N along the launch heading for `--search-backup-seconds` (4 s, about 0.4 m), then sweeps again. After `--max-backups` (2) it sweeps +-60 and then +-120 deg in place.
4. POINT: at once, turn to keep the opening centred, close in until the outline is 40-50% of the frame width (about 0.6-0.77 m) or back off when nearer, and sway on T6 toward the hoop's axis line. The stand-off leaves about 9 deg of pitch before the hoop clips the top or bottom of the 41 deg vertical view. The sideways offset is the range times the angle between the line of sight and the hoop axis; the sway is 2 N per metre of it plus 3 N per m/s of its rate, at most 0.08 N, with a 4 mm deadband, and runs while the heading is within 15 deg of the opening. Since 2026-12-09 every thruster may run at once, so T6 sways while T1 and T2 turn; the separate LINE_UP phase, which ran them in turn, is gone, after a run where the vehicle committed close without lining up and clipped the side of the hoop. The hoop axis heading starts as the launch heading. Each frame's parallax gives its own estimate, and their 2 s mean replaces it when they agree to 12 deg. The parallax's size counts only when band surrounds the opening (`ring_coverage` 0.75 or more); with a crescent it gives the side of the axis, capped at 0.8. POINT commits after 3 frames in a row pointed within 4 deg, level within 4 deg, at the stand-off and within 10 mm of the axis line; after 20 s, within 20 mm. `--hoop-no-commit` ends the run there, for tank tests. Backing off to the stand-off that has not shrunk the hoop by 8% after 5 s means a wall is behind: POINT stops reversing, takes the current distance as its stand-off, and does not BACK_OUT into the same wall. On 2026-12-09 at 23:41 it reversed at 0.20 N for 70 s against the back wall with the hoop at 66-71% of the frame. A clipped opening still moves the height offset: clipped at the top, the opening counts as at least 2 cm above; at the bottom, below. In that run the offset stayed frozen, so the vehicle never rose to bring the top of the opening into view.
5. COMMIT: 0.25 N forward, gentler than the 0.35 N used before 2026-12-09 22:45, turning to keep the opening centred (pure pursuit, 0.5 deg deadband).
6. BLIND: once the outline fills 90% of the frame, or is clipped at 70%, forward on the last heading for (last range + 0.58 m) / `--hoop-pass-speed`, then DONE. Camera gaps and the time limit do not stop it.

**Down sonar while searching.** Only the down sonar is used (role 2, ESP32 sensor S2 by default, `--down-sensor` to change it); the front and side sonars are ignored. It answers on under 20% of pings, so `raspberry_pi/stabilization/sonar_height.py` keeps a reading only if it is under 1 s old and newer than the last, taken with the vehicle tilted under 8 deg, gives a height between the sensor's 2 cm minimum and the 0.91 m water depth, and agrees with the readings before it: the first height needs two readings within 4 s that agree to 4 cm plus 5 cm/s, and later readings must stay within that of the last accepted one, until two agreeing readings replace it. In DESCEND, SCAN and BACK_UP each accepted reading does three things:

- DESCEND stops early once the vehicle is within 3 cm of `--scan-height` (default 0.20 m: the vehicle's centre above the floor; the hoop's centre is at 0.15 m).
- An accepted height sets the search push toward `--scan-height` (see Height, below): 1 N per metre of the difference, gentle both ways, with the integral learning the push that holds height.

A height over 0.75 m counts as impossible while searching: on 2026-12-09 at 21:57 the down sonar read a steady 0.81 m, the water depth, for 15 s while the camera showed the vehicle below the hoop. The search no longer heaves in bursts, which stopped the sweep's turn and let it drift back.

**Floor distance.** Every down sonar reading in a run, tilted under 15 deg, updates the shortest distance to the floor seen (range times the cosine of the tilt). controlsd prints each new shortest distance 2 cm below the last one printed, and the shortest of the run when it ends, and the log has `down_sonar_min_m`. On 2026-12-09 at 22:38 the shortest was 0.072 m, with most readings near the hoop at 0.12 m and over.

With no accepted reading none of this runs and the search is the same as before. From POINT on only the camera steers. `--no-sonar` turns it off for a run.

Every camera angle is levelled with the roll and pitch at the frame's time before use: in the 2026-12-09 21:20 run a heave burst pitched the vehicle 6 deg, which moved the opening 6 deg in the image, and POINT chased it up and down by about 9 cm for 15 s. Close in (POINT with an opening seen in the last 2 s, and COMMIT) a frame with band but no opening does not move the heading goal, because a crescent's centre sits 10-15 deg off the opening; the same run turned toward it until the hoop left the view. No opening for 2 s there backs out. The yaw-sign check is off in hoop mode: it flipped the sign twice on noise in that run.

Close in, it commits rather than backing away: a hoop over 55% of the frame with the opening within 6 deg of the heading and of level, and within 30 mm of the axis line when that is known, goes to COMMIT from POINT, and lost that close, level and on the line it starts the blind pass. In COMMIT, band with no opening for 2 s at that size also starts the blind pass. In the 2026-12-09 21:57 run the vehicle backed away from the hoop at 63-99% of the frame every time.

The hoop lost while close and not level with it (outline over 50%) backs out until the whole opening is in view again. Lost from further away, it holds heading and sweeps around where it was, as the statue mode does.

**Height: gentle, both ways, low in the tank.** The hoop always stands on the floor, so the mission keeps the vehicle low. With the hoop in view (POINT, COMMIT) the correction is 1.5 N per metre of the opening's levelled height offset plus 3 N per m/s of its rate; while searching it is 1 N per metre of the down sonar height minus `--scan-height`, or a 0.06 N sink with no accepted sonar height in the last 3 s. The correction is clipped to 0.10 N down and 0.15 N up. On top of it goes the hold: `--buoyancy`, the learned trim, and a slow integral of the error (0.05 N per metre-second, at most 0.15 N), which learns the push that holds height on a vehicle that floats one run and sinks the next. A sonar height under 0.12 m allows no downward push. The sum goes out as heave pulses between the turning and forward pushes, so the turn never stops for it. COMMIT and BLIND never push up: they send only the learned hold, and only when it pushes down, and learn nothing. Closing in, the opening drifts above the image centre; on 2026-12-09 at 23:23 the camera correction lifted 0.10-0.12 N in COMMIT, BLIND kept it for 12 s, and the down sonar showed the vehicle rise from 0.35 to 0.45 m through the hoop. The log has `height_push_N` and `height_i_N`. On 2026-12-09 at 22:38 the lift-only rule, with `--buoyancy -0.08`, let a floating vehicle rise toward the surface for the whole run while the camera showed the opening 8-26 deg below; at 22:21 the 0.25 N heave bursts overshot by 10-12 deg.

**Sightings that jump are ignored.** A frame whose hoop is over 12 deg from the last second's sightings, or over 1.5 times bigger or smaller than the last one, is dropped unless three such frames in a row agree. `hoop_seg_v2` sometimes marks a patch of the blue wall as the opening at 1-1.9 frame widths; in that run each such frame moved the heading goal by up to 23 deg. Replayed through this rule, the run drops 17 of its 160 sightings, all of them those patches or band-only frames 26 deg off.

**Height trim.** In COMMIT and BLIND the camera's height reading is skewed by the closing range, so neither corrects height from it. They send the hold learned in POINT (`--buoyancy` plus the height integral) when it pushes down, and nothing when it would lift.

**Simulation results** (`test/test_hoop_mission.py`, plant simulator, camera rendering the hoop on the floor through the real target extractor). The simulated sonar reports no echo unless a case says otherwise; before 2026-12-09 it answered every ping, which helped some cases. Largest offset of the vehicle axis from the hoop axis while its centre was inside the band, against 12.8 mm of clearance:

| Case | Offset |
| --- | ---: |
| Rough start, neutral | 3.2 mm |
| Start 0.2 m to port of the axis, 14 deg off | 3.8 mm |
| Sinking 0.02 N / 0.1 N, floating 0.03 N | 4.5 / 5.7 / 4.5 mm |
| 8 px mask jitter, parallax noise 0.1, 30% of frames missed, 0.02 N sink | 5.4 mm |
| Focal length 965 px against the assumed 1283 px | 4.9 mm |
| Light, barely damped, drifting yaw (the statue tests' tank model) | 3.3 mm |
| 0.03 N sink, sonar true on 15% of pings and junk on 5% | 6.6 mm |
| 0.1 N sink, noisy masks, sonar as above, with or without `--buoyancy -0.08` | 5.5 to 13.1 mm: marginal |

Searching with no hoop in view, 0.03 N sinking, neutral or 0.03 N floating, sonar as above: 18 of 18 runs held the vehicle within 6 cm of the search height, most within 3 cm. Without the sonar the sinking vehicle settled on the floor.

These check the logic against a model, not the vehicle. The sideways and vertical dynamics, the surge speed, the reverse speed and the mask noise are all assumptions to measure in the tank. Time a 0.35 N push forward and in reverse over a taped 1 m before the first full pass, and run `--hoop-no-commit` first.

**Hoop, then back to the start, then the statue.** `--mode hoop-statue` runs the hoop mission unchanged, backs up to the start near the surface without turning around, and then runs the statue mission. One camera model covers both, since `hoop_seg_v2` has the testudo class. Start it the way the hoop run starts, at the start wall facing the hoop:

```sh
python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode hoop-statue --yaw-sign -1 --vision-no-hoop --buoyancy 0 --detach
```

1. Hoop leg: every hoop phase and flag as in `--mode hoop`, with `--hold-seconds` (200 s) as its time limit. The run goes on to the return leg when the blind pass ends or the time limit runs out.
2. CLIMB: hold the heading with no forward push while it climbs (below), so it rises clear of the hoop before it moves.
3. BACK: 0.8 N in reverse on T1 and T2 together (`--return-push`), about 0.22 m/s by the drag model, holding the launch heading, until dead reckoning puts it back over the start. It never turns around. The odometer counts from the end of the still period: the push sent times 0.34 m/s per newton forward (`--hoop-pass-speed` over the 0.25 N commit push) or 0.29 m/s per newton in reverse (the hoop back-up's 0.1 m/s at 0.35 N), through a 1.3 s lag, projected on the launch heading. It never asks for more than 1.7 m and gives up after 30 s. `--return-seconds N` backs up for N seconds instead. Sway and drift are not counted, and the reverse speed is untimed.
4. FACE: turn to `--testudo-heading` degrees from the launch heading, + to starboard (default 0: forward again, the heading it faced at the start). A Testudo seen on 3 of 5 frames during the turn starts APPROACH at once.
5. Statue leg: the statue mission's SINK, APPROACH, TOUCH and BACK_OFF, with `--statue-seconds` (300 s) to find and touch it, no lift bursts, and a different SCAN. It looks ahead 4 s, then turns counterclockwise (to port, seen from above) 25 deg at a time: each step turns at up to 12 deg/s, brakes until the turn stops (at most 2 s), and holds still for 0.5 s so the camera sees still frames. The 53 deg view overlaps between steps. Each step ends at the next multiple of 25 deg turned, so coasting past one step does not add up. A circle of 14.4 steps takes about 60 s, untimed in the tank. After each circle with no Testudo it sinks 0.35 N for 3 s, at most twice, then steps on. LOST also steps counterclockwise. The log has `scan_steps`, `scan_circles` and `scan_turned_deg`.

In CLIMB the vehicle climbs: `--return-climb` (0.12 N) up on top of the hold for `--return-climb-seconds` (10 s), about 0.3 m at the model's 4 N per m/s of vertical drag. After that, `--surface-lift` (0.03 N) up on top of the hold through BACK and FACE keeps it rising at about 7 mm/s until it reaches the surface. Pressed against the surface, 0.03 N lifts about 3 cm3 of hull out of the water, so the thrusters stay under. The hold is the push that kept the hoop leg's height: `--buoyancy` plus the height integral, clipped to 0.15 N. The statue leg uses the same hold in place of `--buoyancy`. The climb is timed, not sonar-driven. Turning, reverse and heave run at the same time in the return leg, since all six thrusters may run at once; the heave still goes out as pulses. The log adds `leg`, `hoop_result`, `odometer_m`, `return_hold_N`, `climbing`, `return_distance_m`, `scan_circles` and `surface_reflections_dropped`.

Reflections in the statue leg: the camera runner's pair rule labels left-wall mirror images, and the statue leg skips tracks labelled reflection, as `--mode statue` does. That rule leaves images of the water surface undecided, and this leg searches from near the surface. Testudo stands on the floor, at most 0.25 m tall, below the camera, so the real statue lies below the level line and its surface image lies above it. A statue track whose bottom edge, levelled with the roll and pitch at the frame's time, is more than 2 deg above the level line is dropped as a surface reflection, with or without `--any-statue`.

The odometer gain, the climb height and the hold are untested in the tank. Time the return in the first run and adjust `--return-seconds` or `--return-climb-seconds` if it stops short, hits the wall, or rises too far.

**Find and touch the statue with the camera.** `--mode statue` uses the live camera to find the Testudo statue, steer to it and touch it, with no link in the water:

    python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode statue --detach

It needs the IMU calibration and the motor map, and the vehicle balanced and close to neutral. It never uses the sonars. The camera runner sends each frame's statue tracks to `controlsd` over a Unix datagram socket, and the mission reads them at every control step. The run goes through these phases:

1. Camera loading: keep the vehicle still on the bench. While `controlsd` waits for the camera it reads the gyro, and the mean of the latest 3 s in which it moved less than about 1 deg/s is the gyro bias. The network takes about 45 s to load after boot.
2. START_DELAY, 10 s (`--start-delay`): the camera is recording; put the vehicle in the water, facing the statue if you can. SURFACE_CAL, 5 s: thrusters off, level measured. `--hold-seconds` counts from the end of this still period.
3. SCAN: it holds level and looks straight ahead for 4 s. Then it sweeps left and right around that heading at 5 deg/s, about 1 deg per camera frame: +-45 deg, then +-120 deg, then +-180 deg, stopping the turn at each end before turning back. The camera sees about 53 deg across. It reaches the back in under 3 minutes. After a whole set with nothing seen it SINKs, pushing 0.15 N down on T3-T5 for 3 s (at most twice), and sweeps again. The vehicle sinks slowly, so every 6 s of sweeping it lifts for 2 s with 0.08 N up on T3-T5 alone while the turn coasts: about 0.02 N up on average. Lifting needs all three verticals and turning needs T1 and T2, more than the 3 thrusters allowed at once, so the two take turns. `--scan-lift N` sets the burst force, and 0 turns it off. Nothing measures depth, so set it to match the sink: in simulation, too much lift carried a neutral vehicle near the surface, where the statue on the floor was below the camera's view.
4. APPROACH: it turns toward the statue at up to 5 deg/s. It pushes forward with up to 0.16 N on T1 and T2 together, only while the heading error is under 8 deg and it is turning slower than 2 deg/s, and up to 30% less as the statue grows in the frame. When the statue sits more than 10 deg above or below the image centre and the heading is right, it heaves 0.12 N on T3-T5 for at most 1.5 s, then rests 1.5 s so T1 and T2 can put the heading right.
5. LOST: no statue for 1.5 s. It holds the last heading for 3 s, then sweeps around that heading, first toward the side where it last saw the statue.
6. TOUCH starts when the statue fills 80% of the frame height or spans the frame width, and its vertical centre is within 4 deg of the image centre with its top and bottom visible. The vehicle holds forward thrust at zero while correcting height at close range. If both ends are cropped, it backs up to restore the view. Nothing senses contact, so the 0.40 N forward push is timed for 6 s.
7. BACK_OFF: 3 s with no forward or reverse push so the drift dies down, then 0.15 N reverse for 4 s, then DONE: thrusters off and `controlsd` exits.

Turning is a rate loop on the gyro, not a heading target. On 2026-12-07 a 0.1 N push on T1 and T2 for 2 s turned the vehicle at 32-44 deg/s, and it kept coasting at 11-14 deg/s afterwards. The first statue run, on 2026-12-08, chased a heading that moved at 15 deg/s and spun at 30-77 deg/s; the camera, recording at 5.7 FPS, saw only blur. The rate loop asks for at most 5 deg/s with at most 0.06 N on each of T1 and T2, and at least 0.024 N on each when the rate is off by more than 0.75 deg/s, since the ESP32 sends thrust under 0.02 N as zero. The gyro rate is smoothed over 0.25 s. Before it turns the other way, it brakes until the vehicle turns slower than 1.5 deg/s for 0.5 s, or for 4 s at most: the tank drifts the vehicle 1-2 deg/s, so it may never get slower.

The run on 2026-12-08 at 16:06 spun at up to 44 deg/s. Its log shows the mission pushing to starboard to stop a slow turn to port, and the vehicle turning faster to port. The same PWM on the same motors, 33% and 30% on Pi motors 4 and 5, turned it to starboard at 44 deg/s in the 12-07 `dof_check`, and the camera agrees with the gyro's sign, so the thrusters, not the gyro, changed between the two days; T1 and T2 on each other's outputs would do it and still push forward. The mission now checks: if over 1.5 s the turning pushes it sent add up to more than 0.015 N m s and the turn rate moved more than 6 deg/s the other way, it reverses every turning push and prints a warning. It checks only while T1 and T2 are not also pushing forward. `--yaw-sign -1` reverses them from the start. In simulation with T1 and T2 swapped, it flipped once, peaked at 19 deg/s and touched the statue; wired correctly, it never flipped. Replayed on the 16:06 log, it would have flipped 0.5 s into the wrong-way push, at 15 deg/s.

Small pushes go out as pulses. In the 2026-12-07 `dof_check`, 0.1 N on each of T1 and T2, about 29% PWM, turned the vehicle at 44-47 deg/s; nothing below 23% was ever shown to move it. The statue mission's turns asked for 18-24% and its lift about 19%, and in the tank the vehicle only drifted right and sank. Now a push smaller than 0.1 N per thruster is summed over time and sent as 0.15 s pulses of 0.1 N on each thruster that makes it, so the average push is the one asked for and every pulse spins the propellers. `--min-push N` sets the pulse level per thruster, and 0 sends small pushes as they are. In simulation, with motors that do not start below 26% PWM, the old commands left the vehicle drifting and sinking as in the tank; with pulses it swept both ways, held its height, and touched the statue.

The second statue run on 2026-12-08 turned right a little and then sat still. The gyro bias had been taken during the still period in the water, while the vehicle drifted, so the gyro read a steady turn the vehicle was not making. The rate loop held the measured rate at the scan rate, which kept the vehicle still. In simulation with that drift the same thing happened: one 20 deg step, then 250 s waiting for the turn to stop. The bias now comes from the bench, and the log's `gyro_bias_source` says `bench` or `water`; the output file prints how fast it turned while settling.

Turning and pushing forward use T1 and T2, with T3-T5 only for level. Heave uses T3-T5 alone. The two never run together, so the run stays within 3 thrusters at once. The run does not end early. It ends after 200 s of navigation (`--hold-seconds` changes this), or after it touches the statue and backs off, so from the camera's first frame the whole run is under 4 minutes. If camera frames stop for 2 s, it holds level and still until they come back, and its phase timer waits. If the IMU or the ESP32 link stops answering, the thrusters stay off until they come back. Only an enclosure pressure rise of 20 hPa, a likely leak, stops the thrusters for good. `--no-vision` is refused in this mode. At the end, `controlsd` turns the thrusters off, closes its log, stops the camera so the video is saved, and exits. With `--detach`, the command stays in the terminal until the camera is recording, showing the run's messages, then prints `>>> CAMERA RECORDING: put the vehicle in the water now. The run continues on its own. <<<` and returns. Ctrl-C or a dropped ssh session before that only stops the messages, not the run. After that, the run's output file in `logs/` counts down each second to navigation, and every log line has `camera_recording` and `countdown_s`. `--buoyancy N` adds a steady push down for a vehicle that floats, or up for a negative value.

The statue it steers to is a track the reflection pair rule marked real, or, when there is none, the largest track not marked as a reflection. A lone statue with no reflection in view stays undecided in the vision state, so waiting for "confirmed" would never start a run. `--any-statue` ignores the reflection labels: it steers to the first statue the camera sees, even one marked as a reflection, and keeps following that track while it is in view. When that track is gone it takes the largest one.

The heading goal is the yaw at the time of the frame plus the statue's bearing in the image, so the camera's delay does not make it overshoot. The bearing assumes the camera looks straight ahead along the vehicle, level, with the image right side to starboard. `--camera-focal` sets the focal length in pixels at 1280 wide; the default, 1283, is the 965 px lens value times 1.33 for water behind a flat port. In simulation it still touched the statue with the focal length a third wrong.

Check the camera direction on land before the first tank run. Run with `--dry-run` and the vehicle on a table, hold the statue to the right of the camera, and check that `statue_seen.bearing_deg` in the log is positive and `goal_yaw_deg` is to starboard of `rpy_deg[2]`. A statue below the image centre gives a positive `elevation_deg`. If either sign is wrong, the camera is mounted rotated or mirrored, and this mode must not run in the water until the mission accounts for it. The log also has `statue_phase`, `scan_stage`, `scan_offset_deg`, `sweeps_done`, `paused`, `surge_N`, `heave_N`, `yaw_rate_dps`, `yaw_rate_ref_dps`, `yaw_torque_Nm`, `gyro_bias_source` and `vision_age_s` for each control step.

In the plant simulator, with a pinhole camera that delivers frames 0.12 s late at 15 FPS and a 25 cm statue on the floor 1 m in front of the camera, it touched the statue and backed off after 28 s of navigation. On a plant like the tank, with half the yaw inertia, almost no yaw drag, a noisy gyro and a steady drift, it touched the statue after 79 s when facing it, 188 s when it started 60 deg off and 212 s when the statue was behind; the last is over the 200 s default. It never turned faster than 10 deg/s, 95% of the time under 7 deg/s, and never reversed while turning. When the camera stopped for 18 s it held still and then went on to touch the statue. The simulator has no contact, so these runs show the steering, not what happens when the nose meets the statue.

### 8.2 Simulation results

With the simulator's estimated parameters:

| Test | Result |
|---|---|
| Quiet hold | under 1 cm jitter, under 1 degree tilt |
| 0.5 N push along x | peak 9.4 cm at full PWM and 11 cm at the 50% cap, back within 3 cm in 15 s |
| 0.02 N m roll and 0.01 N m yaw torque | roll under 3 degrees, yaw under 5 degrees |
| Plant with 30% weaker thrust and 25 to 30% more added mass, full PWM | stable, under 5 cm after 20 s. At the 50% cap it cannot hold 0.7 N of buoyancy level. |
| T6 failed | roll and pitch under 3 degrees, height held |
| Calibration dive against a plant with different true values | masses within 4%, yaw inertia within 4%, net buoyancy and centre of buoyancy within 0.5 mm, beam half-angle within 0.2 degrees |
| `controlsd` with fake IMU, ESP32 and DIR pins, scrambled motor wiring | arms, descends, holds within 4 cm, finishes, no overruns |
| Calibration dive through `controlsd` at the 50% cap, plant trimmed to 0.4 N and 1 mm offset | completes and recovers the same values as the direct dive; peak PWM 50% |
| Same, plant at 0.6 N and 4 mm offset | stays level at the surface, stops after 30 s and names the motor limit |
| Trim limits at the 50% cap and 2 N full thrust | descends at 0.3 to 0.5 N with 1 mm offset, and at 0.4 N with 2 mm; not at 0.5 N with 2 mm |
| Both sequence files through `controlsd` with fake ESP32 and DIR pins and a scripted IMU (6 deg nose up, no physics) | every step runs in order and the run ends in DONE; at most 3 thrusters on; peak 80%; `sequence_report` reads the log. This checks the timing, logging and report only, not the control. |
| `--mode edges` with fake ESP32 and DIR pins, a level IMU, and a scripted vehicle that follows the controller's target 1 s behind at up to 0.05 m/s (no physics) | DOWN, FORWARD, LEFT, CORNER and SURFACE in order, each reached, DONE after 128 s; 3 thrusters at most. With a vehicle that does not move: each leg times out, held where it is, and pushes the right way at close to the limits: 0.78 N down, 0.79 N forward and 0.32 N to port, against 0.53, 0.36 and 0.28 N at the old 0.03 m/s settings. This checks the legs, the force directions and the log, not how the vehicle moves. |
| `find_down.json` with a fake ESP32: S1 never replies, S2 faces down and its range follows a scripted 0.06 m/s up or down during each heave step, S3 faces a side wall | the heave steps ask for 0.30 N down and up through T3-T5, 3 thrusters at most; the report shows S2 changing +27 cm on up and -27 cm on down, averaged over 3 pushes each, names S2 the down sonar ("sure") and gives `--down-sensor 2`; S1 is flagged as never replying. |
| `dof_check.json` the same way, with a fake IMU that turns 15 deg/s the commanded way during each turn push and S3 facing port | the report shows S3 +14.6 cm on starboard and -14.2 cm on port, S2 +28 and -28 cm on up and down, every turn the right way, and left = S3, down = S2. With roll reversed in the fake IMU, both roll pushes read WRONG WAY. 3 thrusters at most. |
| `dof_check.json` on the vehicle, 2026-12-07 | heave, surge, sway, yaw, pitch and roll all moved the intended way, by eye. T6's port push rolled the vehicle 1.47 times as hard as its starboard push, which gave `reverse_scale` 1.47 for T6. S2 was valid for 12% of its readings, S3 for 35%, and S1 gave none, so the sonars are logged and no run drives the thrusters from them. |
| `sonar_check.json` the same way, with a fake ESP32 sending firmware-format sonar blocks: S1 down, S2 front, S3 left, S1 out for 3 s, S3 losing 40% of readings with thrusters on | the report names `esp32_sensor` [2, 3, 1] and flags the S1 dropout and the S3 loss with thrusters on. A `sonar_log` file with S2 never replying and S3 stopping at 30 s: both flagged. |

### 8.3 Changes from the plan above, found while building

- The reversal guard blocks small opposite demands, and the allocator then re-solves without the blocked thruster. Without this, a horizontal thruster sat at zero while the allocator still counted on it.
- The guard's threshold is 5% of thruster force. A percent threshold sat just above the 8% deadband and blocked almost every correction.
- The position filter's disturbance state needs process noise 0.2 m/s² per root second. At 0.01 a 0.5 N push moved the vehicle 32 cm.
- The attitude integrator is limited in torque units. An angle limit clipped it below the moment a 3 mm buoyancy offset needs.
- The dive measures buoyancy and the centre of buoyancy from the steady thrust at five attitudes by least squares, not from integrator values. This replaces the float and ramp tests.
- The fits model the 0.12 s thruster lag. Without it, fitted masses read 15 to 30% high.
- The wall sweep turns 2 degrees per second and stops 3 degrees past the echo edge. A fixed 40 degree sweep left the side beams off their walls long enough to drift into the left wall in simulation, where the clearance abort stopped it.
- An untrimmed vehicle can hang tilted past the 7.5 degree sonar beam at the surface. DESCEND therefore holds attitude until the tilt stays under 3 degrees for 1 s, and only then gives the down sonar 5 s to report before the stale-sonar abort applies.
- The position filter drops an axis after 3 s without an accepted echo. Dead reckoning on the accelerometer alone drifted over 1 m during the surface phase, and the descent started from that value.
- Changing the hold point keeps the attitude integrator. Clearing it let the vehicle fall back to its resting tilt and lose the down echo.
- The runtime tells the controller the thrust it actually sent. The output layer's own reversal lock sometimes holds a motor at zero, and the position model and the fits need to know.
- With no bench rig, a verified dive also marks the `motor` section verified, because the fits are in the default curve's units.
- The IMU stage works with the vehicle held by hand. The accelerometer fit uses an ellipsoid through the six pose means, so poses need not line up with gravity. Each capture is the first steady 2 s window, and level is the average of three holds.
- All motors are capped at 50% PWM, from `motor.max_percent`. The dive report states how much of the cap the vertical thrusters need to hold level, and the ballast target tightens under the cap.

### 8.4 Not built or not tested yet

1. Nothing has run on the real vehicle. The first real runs are steps 5 and 6 of section 8.1.
2. The dive's verification run with the new gains. Step 7 is that check for now.
3. Compass calibration. The compass stays untrusted, so yaw drifts slowly with the gyro bias left after the surface measurement.
4. Battery voltage compensation. Thrust falls as the battery drains, and the integrators absorb it.
