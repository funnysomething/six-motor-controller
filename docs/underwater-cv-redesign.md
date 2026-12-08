# Underwater vision redesign: Testudo detection and hoop pose

Status: in progress, December 1, 2026. A trial segmentation model is trained (7.3). Implemented: the recorder's full-FOV change (4.1) and the
first statue slice (step 2, results in 7.1) and an offline hoop pose solver (part of step 6, 7.2).
Nothing has run on the Pi.

Supersedes the architecture in section 8 and the order of work in section 12 of the
[production reference](underwater-vision-production-reference.md). That document's
validity rules, calibration requirements and release gates still apply.

## Summary

1. **Refocus the camera for the dome.** A dome turns the whole scene into a close virtual
   image, nearer than the lens's 20 cm minimum focus. For the 3 in dome, the estimate is to focus at
   about 13 cm in air. A lens focused far away gives 12–16 px edges; the footage measures 13 px (2.1).
2. **Replace hoop detection.** The white test is inverted underwater: it passes 100% of
   the wall samples and 0–79% of the hoop samples. Retuning it cannot work because the
   hoop can be darker than, equal to or brighter than its background.
3. **Fit a cylinder, not an ellipse.** The hoop is a wide band with two rims. Fitting
   both removes the two-way orientation ambiguity that blocks signed yaw today.
4. **Track the statue by colour, then confirm it with a network.** In a 60-frame review,
   an untuned red threshold found the statue in 35 of 36 frames; YOLO26n found 22.
5. **Reject reflections with tank geometry.** The tank is a known box, and your range
   sensors give the vehicle's position, so every reflection's location can be predicted.
6. **Keep the full field of view.** Record 4:3 from the full sensor. The dome keeps the
   lens's in-air view, so the whole hoop fits from 0.39 m.
7. **The hoop pass is limited by sideways error, not yaw.** From the CAD outline the smallest
   circle around the vehicle is 5.50 in in radius against the hoop's 6 in: 12.8 mm all round (1.4).

## 1. Requirements

### 1.1 Functional

| ID | Requirement |
| --- | --- |
| F1 | Detect the real statue; report bearing, range with uncertainty, and visibility |
| F2 | Never report a wall, floor or surface reflection as confirmed |
| F3 | Track the hoop while clipped, against white, blue and cluttered backgrounds |
| F4 | Report hoop centre (m) and signed passage axis (yaw, pitch) in the vehicle frame |
| F5 | Say `unknown` when evidence is missing, stale or ambiguous |
| F6 | Record every live run so it can be replayed through the same code |

### 1.2 Non-functional

| Property | Target | Basis |
| --- | --- | --- |
| Rate | at least 10 Hz | Existing processing target |
| Capture-to-consumer age | p95 at most 150 ms, expire at 200 ms | 0.2 s is the existing expiry |
| Pose error, 0.4–1.0 m | radial at most 4 mm, axis at most 2° (p95) | Under half the 1.4 budget; the rest is for control |
| Confirmed reflections | 0 on held-out sessions | Existing policy: prefer unknown to wrong |

Targets are proposals. None has been demonstrated.

### 1.3 Constraints

- Pi 4B (CPU only) with the IMX500 AI Camera centred in a 3 in hemispherical dome.
  One process may own the camera.
- The tank is 3 × 3 × 7 ft (0.91 × 0.91 × 2.13 m). Its left wall, floor and water surface
  reflect. The tank and hoop cannot be modified.
- Water depth is roughly 3 ft, so the surface is about 0.9 m above the floor.
- Three ultrasonic sensors give x, y, z at about 3 Hz each: floor ("depth"), left side (facing the
  mirror wall) and **forward**.
- Heading must come from the 10-DoF IMU and the other sensors (4.6). The magnetometer is uncalibrated.
- On-sensor export covers **YOLOv8n and YOLO11n only**, for detection, segmentation, pose
  and classification ([Ultralytics](https://docs.ultralytics.com/integrations/sony-imx500/)).
  YOLO26n therefore cannot run on the camera.
- Published YOLO26n ONNX time at 640 px is 128 ms on a **Pi 5**. Expect the Pi 4 to be
  slower, so CPU inference is a fallback.
- The IMU is polled at about 1.25 Hz per component, too slow to support vision tracking.
- Labelled data is 146 dry images from one session, one person and one table.

### 1.4 Clearance budget

This replaces an earlier rectangle estimate, which ignored the piezo, the propellers and the
bottom thruster. The outline below was read from the CAD slide, scaled by its 10.00 in and 12.00 in
dimensions (reading error about ±0.06 in). The hoop is thin paper, so inner and outer diameter are equal
(12 in). Extremes, from the tube axis:

| Part | Reach |
| --- | --- |
| Front vertical propellers (corner) | about 5.5 in, which sets the limit |
| Side motors | 5.0 in left and right |
| Bottom lateral thruster | 4.9 in down |
| Piezo | 3.65 in up |

| Vehicle attitude, moving straight along the hoop axis | Radial margin |
| --- | ---: |
| Square-on, vehicle centred | **12.8 mm** |
| Square-on, with 0.06 in CAD reading error | 11.3 mm |
| Yaw 3° / 5° / 8° | 10.2 / 8.6 / 6.5 mm |
| Pitch −3° / −5° / −8° (worst sign) | 11.3 / 10.4 / 9.0 mm |

The margin shrinks by only about 0.8 mm per degree of yaw. **Sideways and vertical error decide
the pass; yaw is secondary.** Total radial error, perception plus control, must stay under about
10 mm at 3° yaw. The tube axis is within 2 mm of the best centre, so aim the tube axis at
the hoop centre. Measure the real outline, including cables; paper can also deform.

## 2. Evidence from `underwater_test1.mp4`

All 2,306 decodable frames were processed. Scripts are in
[analysis/](underwater-cv-redesign/analysis/). Frame reviews below are one reviewer's
judgment on thumbnails, from the same clip. They compare approaches; they are not
benchmark accuracy.

The file was re-encoded: its metadata names Apple Core Media and FFmpeg, and it is
1.1 Mbps against the recorder's 8 Mbps default. Its original crop and settings are unknown.

### 2.1 Optics

| Measurement | Underwater | Dry set |
| --- | ---: | ---: |
| Median 10–90% edge width | 13 px | 3 px |
| Edge width, sharpest sampled frame | 7.5 px | – |
| Median Laplacian variance | 3.6 | 29 |
| Pixels clipped (≥250), median frame | 0.02% | – |

- **Highlight clipping is rare.** It exceeds 1.6% of pixels in only 10% of frames, although
  exposure jumps do occur (frame 1210 turns the statue orange).
- **Frame-edge clipping is the common problem.** The hoop is visible in about 35 of 60
  sampled frames and fully in view in at most 3.
- **The dome can explain the blur, including the blurred far objects.** A thin dome of radius R, centred on the
  lens, puts a distant scene at 4R from the lens. The lens (4.74 mm, f/1.79) blurs about 2.56 px
  of circle diameter per dioptre at 1280 px wide; a 10–90% edge is roughly 0.7 of that circle.
- **Estimate for the 3 in dome** (R 38.1 mm, paraxial, thin, lens at its centre):

| Object distance in water | Virtual image from lens | Blur circle, focused far | Focused at 0.20 m | Focused at 0.127 m |
| ---: | ---: | ---: | ---: | ---: |
| 0.3 m | 114 mm | 22.4 px | 9.6 px | 2.4 px |
| 0.5 m | 126 mm | 20.3 px | 7.5 px | 0.3 px |
| 1.0 m | 137 mm | 18.6 px | 5.8 px | 1.5 px |
| 2.0 m | 144 mm | 17.7 px | 4.9 px | 2.4 px |

  Focused far, the edges would be about 12–16 px wide. The measured median of 13 px is
  consistent with that, but does not prove it: motion and compression also blur, and the focus setting
  used for the clip is unknown. Dome thickness and lens offset shift these numbers, and 3 in may be
  the inner or outer diameter.
- **The fitted focal length agrees with a dome.** The frame-978 hoop fit is best at 900–980 px. The lens in
  air predicts 980 px, as a centred dome should. A flat window would give about 1,306.

### 2.2 Hoop detector

![White test on frame 1985: green passes](underwater-cv-redesign/white-gate-frame1985.jpg)

| Hand-picked region | Median V | Passes S ≤ 60, V ≥ 160 |
| --- | ---: | ---: |
| Wall (3 regions) | 200–211 | 100% |
| Hoop (5 regions) | 132–171 | 0, 9, 16, 31, 79% |

Over the whole clip the mask covers a median 44% of the frame. Only 430 of 2,306 frames
produced a candidate; 23 of 2,046 candidates passed image checks and none was accepted.

Three causes are structural, so thresholds will not fix them:

1. **Colour polarity.** Candidates must be "white", but the wall is whiter than the hoop.
2. **Clipping is penalised.** [detector.py:94](../raspberry_pi/hoop_vision/detector.py#L94) counts
   off-screen samples as missing edge, and
   [line 89](../raspberry_pi/hoop_vision/detector.py#L89) requires the centre on screen.
3. **Wrong shape.** One ellipse is fitted to a band whose two rims form two ellipses.

Contrast is not hopeless: inner-rim steps are about 35–45 L units (8-bit Lab) and the blue-wall edge about
90. But at frame 2140 the outer-right edge has **no measurable step** against the wall. The
model has to tolerate missing arcs.

### 2.3 Cylinder model

![Two-rim fit on frame 978](underwater-cv-redesign/cylinder-fit-frame978.jpg)

Twenty-four hand-marked rim points on frame 978, fitted with one cylinder:

| Assumed focal length | RMS residual | Yaw | Distance | Band depth |
| ---: | ---: | ---: | ---: | ---: |
| 900 px | 3.1 px | 63.3° | 433 mm | 112 mm |
| 980 px (dome) | 3.3 px | 62.9° | 469 mm | 112 mm |
| 1,306 px (flat port) | 5.2 px | 61.7° | 616 mm | 112 mm |

Yaw and band depth barely depend on calibration; distance depends on it
almost proportionally. **Without calibration, steer on angle and never on range.**
Band depth scales with the 304.8 mm rim diameter. It was first estimated as about 3 in, but at 980 px
a 76 mm band fits frame 978 far worse (RMS 19.8 px, against 3.3 px at 112 mm), so use **112 mm** until
it is measured. In simulation, confusing 76 and 112 mm costs 4–5° of axis at 20° yaw and 1.5–2° at 5°, with
lateral error within about 3 mm (p90) and no wrong branches ([band_depth.py](underwater-cv-redesign/analysis/band_depth.py)).

Simulation at 980 px with 2 px edge noise, 40 trials per case, hoop at 0.5–1.2 m, yaw 5–30°:

| Model | Result |
| --- | --- |
| One rim | Wrong branch 35–62% unclipped (0–57% clipped); ambiguous in 95–100% of unclipped trials |
| Two rims | Wrong branch 0%; median axis error 0.2–0.6°, p90 ≤ 1.0°; position p90 ≤ 4 mm |

This shows that two rims contain the missing information. It does **not** predict field
accuracy: it assumes perfect calibration, known rim identity, visible rims and independent
noise. The real fit's 3 px residual already exceeds the simulated noise.

### 2.4 Statue

![Green: colour blobs. Magenta: YOLO26n at 0.25](underwater-cv-redesign/statue-colour-vs-yolo.jpg)

| 60-frame review | Red threshold | YOLO26n, conf 0.25 |
| --- | ---: | ---: |
| Real statue found (36 visible) | 35 | 22 |
| Frames whose top choice is not the real statue | 6 | not scored |
| Frames with any box on plants, walls or reflections | not comparable | 12 |
| Time per frame (Mac CPU) | 1.1 ms | – |

- YOLO fails on orientation and clipping, and fires on **magenta plants** and blue walls
  as well as reflections. Its training set has no negatives and no water.
- Its reported mAP50 of 0.88 is from a holdout of that same dry session. It says
  nothing about the tank.
- Colour alone is not enough. Of its six wrong top choices, five are reflections (frames 397,
  590, 629, 668, 1326) and one is a plant (1171). Red clutter outside the glass is a further risk.
- Frame 590 matters: the real statue is clipped, so its **reflection is larger**. "Pick the
  biggest blob" is therefore not a safe rule.

## 3. High-level design

```
 IMX500 ── frame + tensor + SensorTimestamp (one request, one owner)
   │   focus for the dome; locked exposure and white balance; full-sensor 4:3
   ▼
 [A] Capture service ───────────────► [R] Recorder (video, tensors, IMU, ranges, metadata)
   │
   ├──► [B] On-sensor YOLO11n-seg: statue, hoop_inside, hoop_outside, opening
   ├──► [C] Red proposals (CPU, every frame, independent of B)
   │
   ▼
 [D] Statue fusion            [E] Hoop geometry
     B + C → bearing, range       region borders → rim arcs → cylinder fit
   │                              │
   ▼                              ▼
 [F] Reflection reasoner  ◄── tank box, vehicle x y z (ultrasonics), gravity (IMU)
   │      real / reflection / undecided
   ▼
 [G] Tracker: one filter per object, in the tank frame
   │
   ▼
 [H] VisionState, 10 Hz, expiring ──► guidance ──► the single motor owner
```

Design rules: B and C fail differently, so each checks the other. D and E never see
track state, so tracking cannot confirm itself. H never sends motor commands.

## 4. Deep dive

### 4.1 [A] Optics and capture

| Setting | Choice | Reason |
| --- | --- | --- |
| Sensor mode | 2028×1520 (4:3), main 1280×960 | Full sensor; 16:9 would crop a quarter of the height |
| Focus | Sweep in water and keep the sharpest; expect about 127 mm in air | Closer than the lens's rated 20 cm; stopping at 0.20 m still leaves 5–10 px of blur circle |
| Exposure | Fixed; start at 8.3 ms, then raise gain | 8.3 ms is one 120 Hz light-flicker period |
| Yaw rate while measuring | ≤10°/s | 8.3 ms at 10°/s ≈ 1.4 px; at 30°/s ≈ 4.3 px |
| White balance | Locked gains, per tank | Colour must mean the same thing in every view |
| Dome | Lens reported centred; keep it fixed and re-check after servicing | Off-centre, the dome adds refraction and distortion |
| Recording | ≥8 Mbps, keep the original file | Keep compression out of the measurements |

With the dome's 66° × 52° view, the full hoop fits with a 10% margin on each side from
**0.39 m** at 4:3, against 0.52 m at 16:9.

If the lens will not focus near enough, add a close-up lens of about +3 dioptre
with the lens at its 20 cm mark (about +8 if it stays at infinity). Focus in the assembled housing, underwater if possible.

#### Full-FOV rule: no stage crops the image

| Stage | Requirement |
| --- | --- |
| Sensor | Request `sensor={'output_size': (2028, 1520), 'bit_depth': 10}` explicitly |
| ISP | Log the applied `ScalerCrop`; stop the run if it covers under 98% of the maximum |
| Main stream, recording | 4:3 only. Lower the resolution before cropping if the Pi cannot keep up |
| Preview | 640×480 (the same 4:3 view) |
| On-sensor network | Whole frame, resized to 640×640. Cover the full sensor with no inference ROI |
| Training and calibration | Resize frames exactly as the sensor does (stretch or padding), or the model sees a different shape |
| Lens correction | Undistort measured *points*, never the image; remapping trims the corners |
| Rim search | Uses local windows only to find edges; the tracked hoop is not limited to a crop |
| Dome and housing | No visible vignetting at the corners; check in water |

The dry dataset sessions confirm the 4:3 path works: at 1280×960 they logged
`ScalerCrop` [10, 16, 4052, 3040], effectively the whole sensor. The recorder now
defaults to this mode and enforces the rule (see [the recording guide](pi-underwater-testing.md)).
`imx500_detect.py` sets `preserve_aspect_ratio=False`; confirm that this stretches the whole
frame rather than cropping.

Stretching costs horizontal detail (1280 → 640) and changes no field of view. Corner pixels are
kept but given less weight in the pose fit, where blur is worst.

### 4.2 [B] One segmentation model

Replace the statue box detector with a single YOLO11n-seg on the sensor (Ultralytics' example
runs at 17 fps). Classes:

| Class | Meaning |
| --- | --- |
| `testudo` | Statue and base, real or reflected |
| `hoop_inside` | Visible inner surface of the band |
| `hoop_outside` | Visible outer surface of the band |
| `hoop_opening` | What is seen through the band |

**Reflections are labelled as objects**, with an `is_reflection` attribute used for scoring.
Labelling them as background would teach the network that identical pixels are both
statue and not-statue. Plants, blue wall and red clutter remain unlabelled negatives.

The classes identify the rims, the production reference's open problem:

| Border between | Is |
| --- | --- |
| opening and inside | far rim |
| opening and outside | near rim |
| inside and background | near rim |
| outside and background | far rim, or a straight silhouette edge (discard) |

Masks are coarse (about 8 px at 1280). They choose *which* edge; section 4.4
measures *where* it is.

### 4.3 [C, D] Statue

The statue is about a 6 in (152 mm) cube. It floats upright, held down by a string to a
weight, so it can sway and spin.

1. Red proposals: hue ≤ 9 or ≥ 174, S ≥ 150, V ≥ 60 at 640 px, morphology, minimum size.
   This is the exact filter reviewed in 2.4. Allow orange when the region is overexposed.
2. Match to network masks. Agreement gives `detected`; one source alone gives `candidate`.
3. Bearing comes from the calibrated ray through the centroid.
4. **Range comes from height, not width.** Height stays near 152 mm while the statue is
   upright; width varies up to 1.41× (215 mm) as it spins. At 980 px the statue is about
   149 px tall at 1 m and 75 px at 2 m. Clipped views give bearing and a range bound only.
5. Its position moves on the tether, so the tracker allows slow drift around an anchor.

### 4.4 [E] Hoop pose

State: centre (3), axis (2). Radius and band depth are measured constants.

1. **Start** from the tracker; otherwise from several poses that match the masks.
2. **Measure:** project both rims; at each of 64 angles search ±20 px along the normal for the
   strongest step of *either* polarity, on a border of the right type. Off-screen and occluded
   samples are skipped, not counted against the fit.
3. **Solve** with robust Levenberg–Marquardt (Huber), dropping silhouette tangents.
4. **Judge** by residual, arc coverage, covariance, and a second solve from the mirrored yaw.
   If both explain the image, report both and set `axis_valid=false`.
5. **Publish** metric range only with a matching calibration ID.

| Phase | Condition | Output |
| --- | --- | --- |
| SEARCH | no hoop regions | unknown |
| FAR | both rims, ≥50% arc | full pose |
| CLIPPED | partial arcs, axis well constrained | pose with larger covariance |
| NEAR | one rim left or within ~0.35 m | centre and bearing only, axis held from IMU, short expiry |
| LOST | no evidence for 200 ms | unknown; guidance withdraws effort |

### 4.5 [F] Reflections

The three mirrors are fixed planes: the left wall, the floor and the water surface. The
vehicle's position comes from the three range sensors. So for every detection:

1. **Place it in the tank.** Combine the bearing, the size-based range and the vehicle pose.
   A real statue or hoop must lie inside the water volume. A reflection lands outside it,
   beyond the mirror it came from (on the "other side" of the left wall, under the floor or above the surface).
2. **Predict reflections from real tracks.** Mirror each confirmed object in all three
   planes. A detection near a predicted image is labelled a reflection, even with no real
   object in view.
3. **Check elevation.** Surface and floor images lie above the water or under the floor once
   IMU attitude is known. Silhouette shape cannot tell upside-down images here: camera roll swamps it.
4. **Pairs.** With two simultaneous matches, the nearer one is real. The virtual image is always
   farther, because the mirror is the perpendicular bisector between object and image. Compare only
   unclipped sizes; frame 590 shows why. Looking along the tank, the left-wall image is also always
   to the left of its object. Size, side and saturation agreed in all 74 unclipped pairs in the clip.
5. **Saturation.** Reflections had lower saturation (medians 184 against 204 over 547 pairs).
   This is soft evidence only.

Requirements and weak points:

- **Heading needs to be good to about 5°, not 1°.** It turns a bearing into a tank position: 5° is 87 mm
  at 1 m and 175 mm at 2 m. A real object at distance d from a mirror is 2d from its image, so objects
  closer to a wall than the position error stay `undecided`. Hoop passing does not use heading; its axis
  is measured relative to the camera.
- Treat the surface as 0.9 m above the floor until the water level is measured.
- The side sensor faces the mirror wall, so it measures that mirror's distance directly.
- With an object and its wall image both visible, the line between them is the wall's normal. That
  gives heading relative to the wall, as accurate as the two ranges allow.
- Ultrasonic beams can return from the statue or hoop, and the **forward** sensor points straight at them;
  reject readings that disagree with the tank size.
- Until the pose is good enough, rules 3–4 still apply and lone detections stay `undecided`.
- Apply the same rules to the hoop, which reflects in the floor and left wall.

### 4.6 [G] Tracking

One filter per object in the tank frame, with motion noise set from measured vehicle motion.
Reuse the current acquisition, expiry and coasting rules.

Heading and attitude from the existing sensors:

| Source | Use | Limit |
| --- | --- | --- |
| Gyro | Short-term heading, at ≥50 Hz | Drifts; today it is read at about 1.25 Hz |
| Accelerometer | Roll and pitch, and the reflection orientation check | Only when not accelerating |
| Magnetometer | Slow heading correction | Calibrate in the hull at several motor powers; reject when the field is disturbed |
| Camera | Tank corner and floor-wall lines give heading modulo 90°; the best drift correction | Needs calibration and visible lines |
| Ultrasonics | Position; a slow scan finds "square to the wall" (shortest range) | Useless for fine heading: 3° changes a 0.45 m range by 0.6 mm |
| BMP280 | Not depth: it measures air pressure inside the hull | – |

Fuse with a small error-state or complementary filter. Motor heartbeats share the I2C bus, so
measure contention before raising the gyro rate.

The three range sensors also drive the existing depth-control motor pairs. Read them through
one shared source so vision and control see the same timestamps.

### 4.7 [H] Contract

```json
{
  "schema_version": 3,
  "t_capture_ns": 0, "t_publish_ns": 0, "expires_ns": 0,
  "calibration_id": "dome-A-2028x1520-001",
  "vehicle_tank_xyz_m": null,
  "testudo": {
    "state": "unknown | candidate | undecided | confirmed",
    "bearing_deg": [0.0, 0.0], "range_m": null, "range_sigma_m": null,
    "tank_xyz_m": null, "clipped": false, "sources": ["seg", "red"], "reflections": 1
  },
  "hoop": {
    "phase": "SEARCH | FAR | CLIPPED | NEAR | LOST",
    "state": "unknown | candidate | undecided | confirmed",
    "center_m": null, "axis": null, "axis_valid": false, "covariance": null,
    "rim_residual_px": null, "arc_coverage": [0.0, 0.0]
  },
  "health": {"sharpness": 0.0, "saturated_frac": 0.0, "fov_coverage": 1.0, "age_ms": 0, "dropped": 0}
}
```

Local socket, newest message only, no queue. Consumers check `expires_ns` themselves so a
stopped camera cannot leave an old command active. Angles are vehicle-frame, in degrees.

### 4.8 Data

| Set | Content | Use |
| --- | --- | --- |
| U0 | ~250 spread frames from `underwater_test1` | Bootstrap only, never a test set |
| U1–U3 | New sessions with fixed optics | Train and validation, split by session |
| U4 | Locked session with measured poses | Final test |
| N | Plants, blue wall, people, red clutter, no target | Negatives, ≥30% |
| S | Rendered cylinder on tank frames, real blur and noise | Pretraining for rim borders |

The [labelling tool](underwater-labelling.md) is built. Labelling is cheap: red masks pre-label the statue, and about 12 rim clicks fit a cylinder
that generates all three hoop masks. A person reviews everything. Do not use horizontal flips as statue
evidence of left/right handedness. Collect U1–U3 **after** 4.1, or the labels
describe a camera you no longer have. Log range readings with every session.

### 4.9 What changes in the code

| Existing | Decision |
| --- | --- |
| `underwater_capture.py` | **Done:** full-sensor 4:3 default, `ScalerCrop` check. Next: exposure, gain and white-balance flags, tensor and range log |
| `hoop_vision/detector.py`, `color.py`, `verification.py`, `ring_alignment.py` | Retire from live use; keep as baseline |
| `hoop_vision/ellipse_guidance.py` | Reuse the normal-search idea; drop white-side gating |
| `hoop_vision/tracker.py`, `types.py` | Keep expiry and unknown-first logic; new state |
| `hoop_vision/orientation.py` | Keep calibration checks; replace single-circle pose |
| `hoop_vision/replay.py`, `evaluate_hoop.py` | Keep; add baseline-versus-new comparison |
| `imx500_detect.py` (modlib) | Replace with Picamera2 so one owner gets frame, tensor and timestamp |
| `train.py`, `export_imx500.py` | Extend to YOLO11n-seg |

## 5. Load and reliability

Budget at 10 Hz (100 ms). Pi numbers are estimates to verify, not measurements.

| Stage | Where | Estimate |
| --- | --- | ---: |
| Segmentation | sensor | ~60 ms, in parallel with the CPU |
| Mask decode | Pi | 10 ms |
| Red proposals | Pi | 5 ms |
| Rim search and fit | Pi | 20 ms |
| Reflections, tracking, publish | Pi | 5 ms |

| Failure | Behaviour |
| --- | --- |
| Sensor model fails or stalls | Statue from colour only, at most `candidate`; hoop `unknown` |
| Blur or saturation over limit | Widen covariance, then `unknown`; show in health |
| Range sensors stale or inconsistent | Reflection rules 1–2 off; lone detections `undecided` |
| Camera stops | Output expires at 200 ms |
| Calibration mismatch | Angles and range withheld |
| CPU overload | Drop frames, newest first; never queue |

Log per run: confirmed time, undecided time, reflection rejections by rule, residuals, age
p95, sharpness. Alert on age above 150 ms or sharpness below the calibrated floor.

## 6. Trade-offs

| Decision | Chosen | Rejected | Cost accepted |
| --- | --- | --- | --- |
| Hoop detection | Learned regions + geometry | Retune HSV/Canny; box detector | Needs labels; boxes give no axis |
| Hoop pose | Cylinder fit | Single ellipse; direct pose network | Needs two dimensions; a pose network needs far more ground truth |
| Model | YOLO11n-seg on sensor | YOLO26n on CPU | Older model, INT8, coarse masks; keeps the CPU free |
| Statue | Colour + network | Network only | Colour is tank-specific; the network covers changes |
| Reflections | Tank geometry + range sensors | Train as background; appearance rules | Needs heading and water depth; avoids memorising one tank |
| Image quality | Refocus first | Enhancement filters, deblurring | Delays training; filters cannot restore lost detail |
| Optical flow, stereo, extra camera | Not now | – | Pi 4B has one CSI port; revisit if NEAR fails |

## 7. Plan and gates

| Step | Work | Gate to continue |
| --- | --- | --- |
| 0 | Measure hoop band depth, hull outline, water level | 1.4 margin ≥10 mm is real |
| 1 | Focus for the dome; lock exposure and white balance; record full-sensor 4:3 | Logged `ScalerCrop` ≥98%; median edge ≤5 px at 0.3–2 m, slow motion |
| 2 | Colour statue tracker + reflection rules 3–4 | No confirmed reflections on replayed clip; ≥85% of clearly visible frames found |
| 3 | In-water calibration; heading source | Held-out reprojection ≤1 px; range error ≤3%; heading ≤5° |
| 4 | Tank-frame reflection rules 1–2 | 0 confirmed reflections over a full tank sweep |
| 5 | Label, train YOLO11n-seg, export, time on Pi | ≥15 fps on sensor; better than colour alone on U3 |
| 6 | Cylinder fit, offline then live | 1.2 targets met on U4; 0 wrong-sign axes |
| 7 | Read-only guidance, heading hold, stand-off, pass | Section 10 gates of the production reference |

Steps 0–2 need no training. **Test early:** whether Picamera2 can decode the segmentation tensor
next to recording. If not, fall back to YOLO11n detection plus mask-free rim search.

### 7.1 Step 2 results

Code: [underwater_vision/](../raspberry_pi/underwater_vision/), replayed with
[statue_replay.py](../scripts/vision/statue_replay.py) on `underwater_test1.mp4`:

| Measure | Result |
| --- | ---: |
| Frames confirmed / undecided / no statue proposal | 638 / 716 / 952 |
| Reviewed frames: wrong confirmations | 0 of 60 |
| Reviewed frames with a real statue: confirmed | 17 of 35 (49%) |
| Confirmed-run frames inspected by eye, wrong | 0 of 77 |
| Processing per frame (Mac CPU) | 0.6 ms median |

No wrong confirmations were found, but **the 85% coverage half of the gate is not met**. A lone
statue, or a pair touching the top of the frame, cannot start a confirmation without position and attitude.
Rules 1–2 should supply that, so do not loosen the pair rule to raise the number. This is the
development clip, reviewed by one person, and the review boxes come from the same red threshold; it is not
held-out accuracy. Tank-frame classification is implemented and unit-tested but has not run on real
sensor data.

### 7.2 Hoop pose results

Code: [hoop.py](../raspberry_pi/underwater_vision/hoop.py) (solver),
[hoop_tracker.py](../raspberry_pi/underwater_vision/hoop_tracker.py),
[hoop_pose_replay.py](../scripts/vision/hoop_pose_replay.py) and the ray-traced benchmark
[hoop_synthetic.py](../scripts/vision/hoop_synthetic.py).

| Test | Result |
| --- | --- |
| Synthetic, 13 px edges, 150 scenes (before the paper and edge-on gates) | 149 trusted, 0 wrong; axis error 0.11° median, 0.99° p95; lateral 0.92 mm p95 |
| Synthetic, fresh seeds before those gates | 1 wrong of 772 trusted |
| Synthetic, fresh seed with those gates | 0 wrong of 370 trusted |
| Synthetic, 40% contrast (before those gates) | 72 of 150 trusted, 0 wrong: it withholds |
| Frame 978, 60 perturbed starts (before those gates) | 60 of 60 converge within about 0.6° and 2 mm laterally of the hand fit |
| `underwater_test1`, automatic search every 10 frames | 31 confirmed, only in the two runs 960–999 and 1350–1355; all 8 sampled frames on the hoop |
| Band depth, 29 frames, six focal lengths | Best at 100–118 mm; 76 mm fits badly (support 0.53 against 0.85) |

"Wrong" means over 5° of axis or 15 mm of lateral error. **The first version of the automatic search locked onto poles, cabinets and glare in most
of 230 confirmed frames.** Requiring rims that are not edge-on, a neutral smooth band and three valid frames removed them, but
those gates were chosen on this clip, so false-lock rates elsewhere are unknown. Coverage is low: the hoop is visible
in roughly 35 of 60 sampled frames. Run 1350–1355 drifts 10° in yaw while clipped, so treat it as doubtful.
No real frame has an independently measured pose, range is uncalibrated, and the search takes about a second per frame on a
Mac. The learned regions (4.2) are still needed to start the solver. Following one hoop takes about 12 ms on a Mac (single start, synthetic).

### 7.3 Trial segmentation model

YOLO11n-seg, started from `yolo11n.pt`, trained 150 epochs on the 200 labelled practice frames
([train_seg.py](../testudo_training/train_seg.py)). **Train and validation come from the same recording**, split into fixed
time blocks with 2 s gaps, and the best epoch was chosen on that validation set. These numbers check the pipeline; they are
not accuracy on new footage. Weights and scores: [underwater_seg_trial](../testudo_training/runs/underwater_seg_trial/).

| Validation, 52 frames | Result |
| --- | --- |
| Statue masks (real and reflected) | 38 of 39 found, 2 false; median IoU 0.97 |
| Hoop inside / opening masks | 19 of 24 and 17 of 23 found; median IoU 0.88 and 0.87 |
| Hoop outside masks | 10 of 21 found; median IoU 0.45 (weakest class) |
| Empty scenes (13) | No hoop or statue predicted; the old YOLO26n fired on 6 |
| Statue boxes, same frames | New model 38/39; colour 39/39; old YOLO26n 16/39 with 17 false |
| Real hoops that gave a solver start | 13 of 18; 3 accepted, all within 3.3° of the clicked label, none wrong |
| Hoop-free frames accepted by the solver | 0 of 24 |

The colour score is not independent: the statue labels started from the same red filter.

**The solver, not the network, limits hoop pose.** Started from the labelled poses themselves, it accepts only 7 of these 18
hoops, mostly because under 35% of the rim is in frame. Where both pass, network starts are within about 3° of the label.
The model misses most upside-down floor reflections of the hoop, and the outside and opening masks sometimes spill into the background.
Next: judge arc coverage against the rim that is in frame and let covariance decide axis validity; label more
floor reflections; then export to IMX500 and time it on the Pi.

### 7.4 Solver: cut-off hoops

Rim coverage was counted against the whole circle, so a hoop partly out of frame failed even when every visible
edge fitted. Coverage now counts only the in-frame part of each rim that should be visible (at least 60% near, 50% far),
plus a minimum angular spread (25% and 20% of the circle) so a short arc cannot decide the pose alone.
The axis is trusted only with longer arcs (35% near, 30% far): on real frames, quarter-circle arcs gave outlines on
the same edges whose axes differed by up to 14°.

| Check | Before | After |
| --- | ---: | ---: |
| Synthetic cut-off hoops, held-out seeds: accepted | 169 | 210 |
| Same: wrong (over 5° or 15 mm) | 0 | 0 |
| Real hoops, started from your labels: accepted (train / validation blocks) | 19 / 7 | 28 / 11 |
| Real hoops: axis trusted, all 73 | not measured | 19, none over 4° from the label |
| Random starts on hoop-free real frames: accepted | not run | 0 of 1,140 |

The real-frame comparison is against clicked labels at an assumed focal length, so differences of a few degrees are
within label error. A range cutoff for trusting the axis is written but switched off (`min_axis_range`) until range is calibrated.

On the full `underwater_test1` replay with the trial model, confirmed hoop frames rose from 89 to 107 and candidates from 150
to 310. Every fourth rim frame was checked by eye, and no confirmed lock is off the real hoop. Candidates do appear on the hoop's reflection in
the left wall (frames 1520–1536): hoop reflections are not yet rejected (4.5 rules 1–2).

### 7.5 Old system against new, same frames

Scored on your labelled practice frames by [compare_systems.py](underwater-cv-redesign/analysis/compare_systems.py)
([per-frame results](underwater-cv-redesign/compare_systems.json)). Validation blocks (55 frames) were never trained on;
"all" (198 frames) includes frames the new model trained on. Old: YOLO26n `testudo-3`, following its most confident box,
and the ellipse hoop tracker's logged output. New: the red statue tracker, the trial segmentation model and the
cylinder solver, each frame on its own (no tracking history for the hoop).

| Statue, frames with a real statue | Old, conf 0.25 | Old, conf 0.5 | New red tracker |
| --- | ---: | ---: | ---: |
| Validation: follows the real statue | 19 of 25 | 17 of 25 | 11 of 25 |
| Validation: follows something else | 8 of 55 frames | 4 | **0** |
| All: follows the real statue | 81 of 112 | 63 | 61 |
| All: follows something else | 24 of 198 frames | 16 | **0** |
| Frames with no statue: any box at all (validation / all) | 8 of 23 / 22 of 79 | 4 / 15 | 0 / 0 |

The segmentation model detects statues, real and reflected, without deciding which is real: 42 of 43 in validation,
3 false. Section 7.6 wires it into the reflection rules.

| Hoop | Old ellipse tracker | New model + solver |
| --- | ---: | ---: |
| Validation hoop frames with a position | 0 of 20 | 5 of 20 |
| Validation: axis trusted | 0 | 3 (median 1.7°, max 3.3° from label) |
| All hoop frames with a position / axis | 0 / 0 of 73 | 24 / 8 (axis max 6.6° from label) |
| Hoop-free frames accepted (validation / all) | 0 / 0 | 0 / 0 |
| Whole clip, 2,306 frames, with tracking | 0 accepted | 107 confirmed, 310 candidate |

Median time per frame on a Mac: old YOLO26n 14.5 ms, segmentation 18.3 ms, red tracker 1.4 ms (Pi times unmeasured).

The old detector follows the real statue more often but follows something else in about one frame in seven. The new
red tracker never did, at the cost of withholding more often, which is the rule in 1.2. Lateral hoop errors against the labels
(median 17 mm in validation) mostly reflect uncalibrated range and clicked labels, not measured truth. All of this is one recording.

### 7.6 Segmentation statues through the reflection rules

The trial model's statue masks now feed the same pair rule, saturation check and tracker as the red blobs
(`blobs_from_masks`, with median saturation over the mask so shaded faces do not swamp it). Labels are used only
for scoring. Replay: [statue_seg_replay.py](../scripts/vision/statue_seg_replay.py), video
`camera_results/underwater_seg_trial/underwater_test1_statue_reflections.mp4`.

| Statue | Old YOLO26n 0.25 | Red tracker | Model + rules |
| --- | ---: | ---: | ---: |
| Validation: follows the real statue | 19 of 25 | 11 | **12** |
| Validation: follows something else | 8 of 55 | 0 | **0** |
| All: follows the real statue | 81 of 112 | 61 | **73** |
| All: follows something else | 24 of 198 | 0 | 2, both unlabelled real statue (below) |
| Whole clip: frames with a target | not comparable | 638 of 2,306 | **772** |

No labelled statue was ever given the wrong side: real statues were called real (73) or undecided (39), never
reflection; reflections were called reflection (55), undecided (10) or missed (1), never real. Frames 1016 and 1020
count as "something else" only because the real statue, labelled at 1007 and followed as the same track since frame 1000,
has no label there. Validation gains are small (one frame) because most validation misses are lone statues,
which rule 5 leaves undecided until tank geometry (rule 3) is wired in. Rules and tracker add 2.4 ms a frame on a Mac.

The replay scripts now count decoded frames: the clip header says 2,366 frames, the clip has 2,306, and the
trial-block captions in the earlier replay video were off for frames near block edges. The comparison in 7.5 used the right count.

### 7.7 IMX500 export

The trial model is exported for the camera at a 640x480 input, so the whole 4:3 sensor reaches the network
unstretched. The export ran on a Mac (Sony's converter is Java). Calibration used training frames only. It
uses 5.8 of 8 MB on chip. On the 52 validation frames, the int8 network (simulated on the Mac) found
37 of 39 statues against 38 for float. Hoop regions moved by at most one each, and the int8 and float masks
overlap with a median IoU of 0.96 to 0.99. The Pi runner `raspberry_pi/imx500_seg.py` decodes the masks and runs the
reflection rules and, optionally, the hoop solver. It logs timings per frame. The camera itself has not run the network
yet, so Pi frame rate and CPU cost are still unmeasured. Steps: `testudo_training/IMX500.md`.

### 7.8 Frame rate work (December 2026)

The first Pi run gave about 3.5 FPS against 15 for the old detector. The likely main cost is turning the
network output into Python data: 625,800 numbers per frame against about 1,800. Pi timings are still to be measured;
the runner now logs them (`meta_ms`, `parse_ms`).

- Hoop solver: same results, less time. On 354 clip frames every hoop start, fit and tracker state equals the
  old code exactly. On a Mac, under the same load, the tracker went from a 794 ms to a 113 ms median per frame,
  `start_pose` 925 to 120 ms and `fit_hoop` 101 to 54 ms.
- Statue blobs 10.6 to 4.0 ms per frame, again with identical output.
- With `--hoop`, the hoop tracker runs in its own process on the newest frame. With a simulated 30 FPS camera
  on a Mac: camera loop 30 FPS against 17.3 inline, hoop updates 17.1 against 17.3 per second.
- An 8-mask-map model sends a quarter of the data. Its statue results are as good, but int8 finds 14 hoop openings
  of 23 against 17, so it is an option for a Pi test, not the default (`testudo_training/IMX500.md`).

## 8. Settled facts and open questions

Settled on December 1, 2026:

| Question | Answer |
| --- | --- |
| Hull tube | 3.29 in **diameter** (confirmed by the CAD's Ø mark; the slide text says IR) |
| Hoop | 12 in diameter, thin paper, so inner equals outer |
| Vehicle | 10 in wide, 16.31 in long; outline from CAD (1.4) |
| Camera | Centred in a 3 in dome (the CAD slide draws it nearer 2.4 in) |
| Tank | 3 × 3 × 7 ft, water about 3 ft deep; reflections from the left wall, floor and surface |
| Statue | About 6 in cube; floats upright on a weighted string from its base |
| Position and heading | Range sensors forward, left (the mirror wall) and down; heading from the 10-DoF IMU with the other sensors |
| Clip origin | Unknown; the file shows a re-encode |

Still open:

- Exact band depth: about 110 mm (4.3 in) from 29 fitted frames, to be confirmed with a ruler.

## 9. Revisit when

- NEAR-phase error dominates: add a second wide camera.
- The tank, water level or lighting changes: colour limits, mirror planes and U4 must be redone.
- A Pi 5 or accelerator arrives: newer models and larger masks become practical.
- Heading becomes reliable: also fit the floor and wall planes from the range sensors.

## Sources

[Ultralytics IMX500](https://docs.ultralytics.com/integrations/sony-imx500/) ·
[Ultralytics Raspberry Pi](https://docs.ultralytics.com/guides/raspberry-pi/) ·
[AI Camera lens and modes (retailer listing)](https://www.waveshare.com/raspberry-pi-ai-camera.htm) ·
[Refractive calibration](https://arxiv.org/abs/2405.18018) ·
[Flat and dome ports](https://isprs-archives.copernicus.org/articles/XLII-2-W3/481/2017/) ·
[Circle pose ambiguity](https://arxiv.org/abs/1804.04922)
