#!/usr/bin/env python3
"""Replay a video through the red statue tracker; write JSONL, summary and annotated MP4."""

import argparse
import json
from pathlib import Path
import sys
import time

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from raspberry_pi.underwater_vision import StatueTracker, detect_statues  # noqa: E402
from raspberry_pi.underwater_vision.state import health, vision_state  # noqa: E402

COLORS = dict(real=(0, 255, 0), reflection=(255, 0, 255), undecided=(0, 200, 255))


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / max(area(a) + area(b) - inter, 1e-9)


def replay(video, output, save_video=True):
    output.mkdir(parents=True, exist_ok=False)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f'Cannot open {video}')
    fps = capture.get(cv2.CAP_PROP_FPS) or 10.
    tracker, rows, writer, millis = StatueTracker(), [], None, []
    with (output / 'observations.jsonl').open('w') as log:
        index = 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            started = time.perf_counter()
            tracked = tracker.update(detect_statues(image), index / fps)
            millis.append((time.perf_counter() - started) * 1e3)
            ns = int(index / fps * 1e9)
            row = vision_state(tracked, ns, ns, image_health=health(image))
            row.update(frame=index, blobs=[dict(box=list(b.box), label=t.label, track=t.id,
                       saturation=b.saturation, clipped=sorted(b.clipped)) for b, t in tracked])
            log.write(json.dumps(row, allow_nan=False) + '\n')
            rows.append(row)
            if save_video:
                if writer is None:
                    writer = cv2.VideoWriter(str(output / 'statue-tracking.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                             fps, (image.shape[1], image.shape[0]))
                for blob, track in tracked:
                    x0, y0, x1, y1 = (int(v) for v in blob.box)
                    cv2.rectangle(image, (x0, y0), (x1, y1), COLORS[track.label], 4)
                    cv2.putText(image, f'{track.label} #{track.id}', (x0 + 4, max(y0 + 28, 28)), 0, .9, COLORS[track.label], 2)
                cv2.putText(image, f"{index / fps:.1f}s {row['testudo']['state']}", (10, 705), 0, 1, (0, 255, 255), 2)
                writer.write(image)
            index += 1
    capture.release()
    if writer is not None:
        writer.release()
    return rows, millis


def evaluate(rows, labels):
    """Compare with reviewed frames. real_box null means no real statue box in that frame."""
    result = dict(reviewed=0, real_boxes=0, confirmed_correct=0, confirmed_wrong=0, withheld=0,
                  real_called_reflection=0, reflection_called_real=0, wrong_frames=[])
    for item in labels['frames']:
        row, box = rows[item['frame']], item['real_box']
        result['reviewed'] += 1
        result['real_boxes'] += box is not None
        if row['testudo']['state'] == 'confirmed':
            good = box is not None and iou(row['testudo']['box_px'], box) >= .3
            result['confirmed_correct' if good else 'confirmed_wrong'] += 1
            if not good:
                result['wrong_frames'].append(item['frame'])
        elif box is not None:
            result['withheld'] += 1
        for blob in row['blobs']:
            same = box is not None and iou(blob['box'], box) >= .3
            result['real_called_reflection'] += same and blob['label'] == 'reflection'
            result['reflection_called_real'] += not same and blob['label'] == 'real'
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='new directory')
    parser.add_argument('--labels', type=Path, help='reviewed frames JSON')
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args(argv)
    rows, millis = replay(args.video, args.output, not args.no_video)
    states = {}
    for row in rows:
        states[row['testudo']['state']] = states.get(row['testudo']['state'], 0) + 1
    summary = dict(video=str(args.video), frames=len(rows), states=states,
                   processing_ms=dict(median=sorted(millis)[len(millis) // 2], p95=sorted(millis)[int(len(millis) * .95)]),
                   note='Counts are availability, not accuracy. No IMU, range or calibration data was used.')
    if args.labels:
        summary['review'] = evaluate(rows, json.loads(args.labels.read_text()))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
