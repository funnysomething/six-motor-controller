#!/usr/bin/env python3
"""Segmentation statues through the reflection rules: render a video and score it against labels.

Every frame: segmentation model -> statue masks -> blobs -> pair rule -> tracker. The tracker's single
confirmed real statue is the target. Labelled frames are scored like compare_systems.py, so the result
sits beside the old YOLO26n and the red tracker. Labels are used only for scoring, never for detection.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from raspberry_pi.underwater_vision import StatueTracker, blobs_from_masks  # noqa: E402
from scripts.vision.evaluate_seg import box_iou, predictions  # noqa: E402
from scripts.vision.hoop_labels import fill  # noqa: E402
from scripts.vision.label_tool import Session, trial_split  # noqa: E402
from scripts.vision.seg_replay import count_frames  # noqa: E402

COLORS = dict(real=(0, 220, 0), reflection=(0, 0, 255), undecided=(0, 220, 255))


def mask_box(polygon, shape):
    ys, xs = np.nonzero(fill(polygon, shape))
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


def target_outcome(choice, real, reflections):
    if choice is None:
        return 'withheld' if real else 'correct_none'
    if any(box_iou(choice, r) >= .5 for r in real):
        return 'real'
    return 'reflection' if any(box_iou(choice, r) >= .5 for r in reflections) else 'other'


def draw(view, tracked, target, lines):
    for blob, track in tracked:
        x0, y0, x1, y1 = (int(v) for v in blob.box)
        color = COLORS[track.label]
        thick = 5 if track is target else 2
        cv2.rectangle(view, (x0, y0), (x1, y1), color, thick)
        text = ('TARGET ' if track is target else '') + f'{track.label} #{track.id}'
        cv2.putText(view, text, (x0, max(y0 - 8, 20)), 0, .8, color, 2)
    h, w = view.shape[:2]
    cv2.rectangle(view, (0, h - 34 * len(lines) - 12), (680, h), (0, 0, 0), -1)
    for k, line in enumerate(lines):
        cv2.putText(view, line, (10, h - 34 * (len(lines) - k) + 14), 0, .8, (255, 255, 255), 2)
    for k, (name, color) in enumerate(COLORS.items()):
        cv2.putText(view, name, (w - 180, 30 + 28 * k), 0, .7, color, 2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('video', type=Path)
    parser.add_argument('labels', type=Path, help='label session directory')
    parser.add_argument('output', type=Path, help='new .mp4 path; scores go beside it as .json')
    parser.add_argument('--conf', type=float, default=.4)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')
    from ultralytics import YOLO
    model = YOLO(str(args.model))
    session = Session(args.labels)
    by_frame = {int(n[-10:-4]): i for i, n in enumerate(session.names)}
    capture = cv2.VideoCapture(str(args.video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 10.
    total = count_frames(args.video)
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    tracker, rows, index, millis = StatueTracker(), [], 0, []
    clip = dict(frames=0, target=0, statue_seen=0)
    while True:
        ok, image = capture.read()
        if not ok:
            break
        shape = image.shape[:2]
        found = predictions(model.predict(image, conf=args.conf, imgsz=640, device=args.device,
                                          verbose=False, retina_masks=True)[0], shape)
        started = time.perf_counter()
        blobs = blobs_from_masks([m for n, m, _ in found if n == 'testudo'], image)
        tracked = tracker.update(blobs, index / fps)
        target = tracker.target(index / fps)
        millis.append((time.perf_counter() - started) * 1e3)
        clip['frames'] += 1
        clip['target'] += target is not None
        clip['statue_seen'] += bool(blobs)
        block = trial_split(index, total - 1)
        if index in by_frame and not (label := session.load(by_frame[index]))['skip']:
            real = [mask_box(s['polygon'], shape) for s in label['statues'] if not s['reflection']]
            refl = [mask_box(s['polygon'], shape) for s in label['statues'] if s['reflection']]
            row = dict(frame=index, block=block, real=len(real), refl=len(refl),
                       seg_tracker=target_outcome(target.blob.box if target else None, real, refl), statues=[])
            for truth, is_real in [(b, True) for b in real] + [(b, False) for b in refl]:
                best = max(tracked, key=lambda bt: box_iou(bt[0].box, truth), default=None)
                hit = best is not None and box_iou(best[0].box, truth) >= .5
                row['statues'].append(dict(truth='real' if is_real else 'reflection',
                                           label=best[1].label if hit else 'missed'))
            rows.append(row)
        status = (f'target: statue #{target.id}' if target else
                  'target: none (statue seen, not confirmed real)' if blobs else 'target: none')
        lines = [f'{index / fps:6.1f}s  frame {index}  ({ {"val": "validation block", "train": "training block"}.get(block, "gap") })',
                 status]
        view = image.copy()
        for name, mask, _ in found:
            if name == 'testudo':
                view[mask] = (.7 * view[mask] + .3 * np.array((0, 140, 255))).astype(np.uint8)
        draw(view, tracked, target, lines)
        writer.write(view)
        index += 1
    writer.release()
    out = args.output.with_suffix('.json')
    out.write_text(json.dumps(dict(clip=clip, rules_ms_median=round(float(np.median(millis)), 2), rows=rows),
                              indent=1, default=float))
    print(json.dumps(clip), f'scores -> {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
