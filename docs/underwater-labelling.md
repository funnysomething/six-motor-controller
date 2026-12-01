# Label underwater frames

A local browser tool for the four segmentation classes in the
[redesign](underwater-cv-redesign.md): `testudo`, `hoop_inside`, `hoop_outside`, `hoop_opening`.
Nothing is uploaded; the server listens on 127.0.0.1 only. Use the hoop environment from the repository root.

Label footage recorded **after** refocusing the lens (redesign 4.1). `underwater_test1.mp4` is useful
for practice and bootstrap training only.

## 1. Pick frames

```sh
.venv-hoop/bin/python scripts/vision/label_tool.py select camera_results/SESSION/clean.mp4 datasets/underwater/SESSION --count 200
```

This keeps the sharpest frame in each time slice and drops near-duplicates. Add `--bootstrap` for old-optics footage;
export then refuses to use it for validation or test. Use one folder per recording session.

## 2. Label

```sh
.venv-hoop/bin/python scripts/vision/label_tool.py serve datasets/underwater/SESSION
```

Open http://127.0.0.1:8090.

- **Hoop:** press 1 and click 5 or more spread-out points on the near rim (the edge closer to you). Press 2 and click 3 or more
  on the far rim. Press Enter. The tool fits the cylinder and can snap it to image edges. Check that both outlines sit on the band.
- **Statue:** red outlines are suggested. Delete wrong ones; press 3 to outline a missed one, Enter to close it.
- **Real or reflection:** every statue and hoop must be marked before saving. Label reflections too; use the
  "Reflection" setting rather than leaving them out.
- **In front of hoop (4):** outline plants or anything covering the hoop, so its pixels leave the hoop masks.
- **Ignore area (5):** outline a hoop that is too close or too cut off to fit. Export greys it out, so it counts neither as
  hoop nor as background, and the frame's statue is kept. Use it sparingly; skip the frame if there is nothing else worth keeping.
  Never save a visible hoop as an empty frame.
- **Space** saves as reviewed and moves on. Saving an empty frame makes it a reviewed negative. **X** skips a frame you cannot judge.

Keys: A/D back and next, Z undo a point. Unsaved changes are kept only until you leave the frame (you are asked first).

Suggestions and fits are not ground truth. If a fit reports more than about 6 px, or the outline is off the band, delete it and click again.

## 3. Export

```sh
.venv-hoop/bin/python scripts/vision/label_tool.py export datasets/underwater/export-01 \
  --train datasets/underwater/A datasets/underwater/B --val datasets/underwater/C --test datasets/underwater/D
```

Each session goes to exactly one split. Unreviewed and skipped frames are left out. The output is a YOLO segmentation
dataset, plus `reflections.json` (which objects are reflections, in label order) for scoring and
`summary.json` with counts. Aim for at least 30% negatives.
`testudo_training/train.py` still accepts only the old one-class detection data; segmentation training is the next step.

Limits: shapes with holes are joined by thin cuts because YOLO polygons cannot hold holes. A crushed or bent hoop does not match
the cylinder; skip frames where the outlines do not fit.
