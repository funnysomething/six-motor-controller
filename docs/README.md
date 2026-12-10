# Hoop vision documentation

- [Label underwater frames](underwater-labelling.md) explains the browser labelling tool and dataset export.
- [Underwater vision redesign](underwater-cv-redesign.md) proposes the Testudo and hoop-pose architecture, based on `underwater_test1.mp4`.
- [Underwater camera calibration plan](underwater-camera-calibration-plan.md) provides the checklist for focus, camera settings, geometry and vision validation before submarine integration.
- [Underwater stabilization controls](stabilization-controls.md) designs six-axis station keeping, thruster allocation, and the IMU, thruster and buoyancy calibration stages.
- [Piezo move commands](piezo-commands.md) sends direction, time and strength commands to the submarine through the water.
- [Raspberry Pi underwater recording and live testing](pi-underwater-testing.md) covers clean training video, browser preview and optional live hoop tracking.

- [Paired boundaries and alignment/view cues](hoop-paired-alignment.md) describes
  the inner/outer overlays, near-front-on indication and side-view handling.
- [Experimental boundary tracking improvements](hoop-boundary-improvements.md)
  describes the new local refitter and the manual comparison procedure.
- [Slow-motion local continuity lock](hoop-continuity-lock.md) explains the
  current tracking preference, maintenance limits and validation results.
- [Live iPhone review and proposed improvements](live-hoop-review-2026-11-03.md)
  records observed boundary switching, dropouts and next implementation steps.
- [HSV white-material gating and measured tradeoffs](hoop-hsv-color-gating.md)
  records the current color checks and the latest media rerun.
- [Live iPhone / Continuity Camera setup](iphone-continuity-camera.md) explains
  wireless camera selection, the local preview and freshness limits.
- [Production development reference and improvement roadmap](underwater-vision-production-reference.md)
  is the starting point for the final camera, housing and submarine inside water.
- [Latest tracker results and limitations](hoop-ellipse-tracking-results.md)
  records the ellipse-first prototype's measured behavior and known errors.
- [Setup, replay, evaluation and calibration usage](../raspberry_pi/hoop_vision/README.md)
  explains how to run the current implementation.
- [Retained evaluation](hoop-vision/ellipse-tracking/evaluation.json),
  [10 fps summary](hoop-vision/ellipse-tracking/10fps-summary.json) and
  [provenance manifest](hoop-vision/production-reference-manifest.json)
  preserve the latest evidence and file identities.

Original inputs remain in `ENEE408V Hoop/`. The latest annotated video is
[ellipse-tracking.mp4](hoop-vision/ellipse-tracking/ellipse-tracking.mp4).
Selected generated media and full logs are now versioned under `camera_results/`;
videos and ZIP files use Git LFS. See the recording guide for download options.
Only the final 10 fps, 5 fps, 15 fps and
source-rate runs are retained locally. Superseded experiments and reports have
been removed.
