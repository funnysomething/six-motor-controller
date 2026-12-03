"""Old vs new vision on the same frames, scored against the practice labels.

Run from the repository root with the training environment (ultralytics). Frames: every labelled,
non-skipped frame of underwater_test1, reported separately for the trial validation blocks (never
trained on) and all labelled frames. Old: YOLO26n testudo-3 and the logged ellipse hoop tracker.
New: red statue tracker (confirmed real only), trial YOLO11n-seg model, and the cylinder solver
started from its masks. Labels mark statues real or reflection; hoop poses are clicked, not measured.
"""

import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from raspberry_pi.underwater_vision import StatueTracker, detect_statues  # noqa: E402
from raspberry_pi.underwater_vision.hoop import Camera, HoopModel, HoopPose, axis_error_deg, fit_hoop  # noqa: E402
from scripts.vision.evaluate_seg import predictions  # noqa: E402
from scripts.vision.hoop_init import start_pose  # noqa: E402
from scripts.vision.hoop_labels import fill  # noqa: E402
from scripts.vision.label_tool import Session, trial_split  # noqa: E402
from raspberry_pi.underwater_vision.segmentation import largest_hoop  # noqa: E402


def box_iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / max(area(a) + area(b) - inter, 1e-9)


def mask_box(polygon, shape):
    ys, xs = np.nonzero(fill(polygon, shape))
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


def target_outcome(choice, real, reflections):
    """One system output per frame: the box it would steer to, or None."""
    if choice is None:
        return 'withheld' if real else 'correct_none'
    if any(box_iou(choice, r) >= .5 for r in real):
        return 'real'
    return 'reflection' if any(box_iou(choice, r) >= .5 for r in reflections) else 'other'


def main():
    from ultralytics import YOLO
    session = Session(ROOT / 'datasets/underwater/practice')
    by_frame = {int(n[-10:-4]): i for i, n in enumerate(session.names)}
    old_yolo = YOLO(str(ROOT / 'testudo_training/runs/testudo-3/weights/best.pt'))
    seg = YOLO(str(ROOT / 'testudo_training/runs/underwater_seg_trial/weights/best.pt'))
    old_hoop = {}
    for line in (ROOT / 'camera_results/underwater_test1_hoop_tracking.observations.jsonl').open():
        row = json.loads(line)
        old_hoop[row['frame_index']] = row.get('accepted_target') is not None
    capture = cv2.VideoCapture(str(ROOT / 'camera_results/underwater_test1.mp4'))
    tracker, rows, index = StatueTracker(), [], 0
    camera = Camera(980, 980, 640, 360, (1280, 720))
    timing = dict(old_yolo=[], seg=[], colour=[], solver=[])
    while True:
        ok, image = capture.read()
        if not ok:
            break
        started = time.perf_counter()
        tracked = tracker.update(detect_statues(image), index / 10)
        timing['colour'].append(time.perf_counter() - started)
        if index in by_frame and not (label := session.load(by_frame[index]))['skip']:
            shape = image.shape[:2]
            real = [mask_box(s['polygon'], shape) for s in label['statues'] if not s['reflection']]
            refl = [mask_box(s['polygon'], shape) for s in label['statues'] if s['reflection']]
            row = dict(frame=index, block=trial_split(index, 2305), real=len(real), refl=len(refl))
            # Old statue: the most confident box is what a follower would steer to.
            for conf in (.25, .5):
                started = time.perf_counter()
                boxes = old_yolo.predict(image, conf=conf, imgsz=640, verbose=False, device='mps')[0].boxes
                timing['old_yolo'].append(time.perf_counter() - started)
                top = tuple(boxes.xyxy[int(boxes.conf.argmax())].tolist()) if len(boxes) else None
                row[f'old_{conf}'] = target_outcome(top, real, refl)
                row[f'old_{conf}_boxes'] = len(boxes)
            confirmed = [b for b, t in tracked if t.label == 'real']
            row['colour'] = target_outcome(confirmed[0].box if len(confirmed) == 1 else None, real, refl)
            started = time.perf_counter()
            found = predictions(seg.predict(image, conf=.4, imgsz=640, device='mps', verbose=False, retina_masks=True)[0], shape)
            timing['seg'].append(time.perf_counter() - started)
            statues = [m for n, m, _ in found if n == 'testudo']
            boxes = [(np.nonzero(m)[1].min(), np.nonzero(m)[0].min(), np.nonzero(m)[1].max() + 1, np.nonzero(m)[0].max() + 1)
                     for m in statues if m.any()]
            row['seg_statue_found'] = sum(any(box_iou(b, r) >= .5 for b in boxes) for r in real + refl)
            row['seg_statue_false'] = sum(not any(box_iou(b, r) >= .5 for r in real + refl) for b in boxes)
            truths = [HoopPose(tuple(h['center']), h['yaw'], h['elevation']) for h in label['hoops'] if not h['reflection']]
            row['hoop_real'] = len(truths)
            row['hoop_free'] = not label['hoops'] and not label.get('ignore')
            row['old_hoop'] = old_hoop.get(index, False)
            regions = largest_hoop(found, shape)
            started = time.perf_counter()
            start = start_pose(*regions, camera) if regions else None
            fit = fit_hoop(image, start[0], camera) if start else None
            timing['solver'].append(time.perf_counter() - started)
            row['new_hoop'] = 'none' if fit is None or not fit.accepted else 'axis' if fit.axis_valid else 'position'
            if truths and fit is not None and fit.accepted:
                row['hoop_axis_error'] = min(axis_error_deg(fit.pose, t) for t in truths)
                row['hoop_lateral_mm'] = min(1e3 * float(np.hypot(*(np.subtract(fit.pose.center, t.center)[:2]))) for t in truths)
            rows.append(row)
        index += 1
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('compare_systems.json')
    out.write_text(json.dumps(dict(rows=rows, ms={k: round(1e3 * float(np.median(v)), 1) for k, v in timing.items() if v}), indent=1, default=float))
    print(f'{len(rows)} labelled frames scored; wrote {out}')


if __name__ == '__main__':
    main()
