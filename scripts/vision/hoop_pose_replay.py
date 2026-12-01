#!/usr/bin/env python3
"""Replay a video through the cylinder hoop tracker, using an offline grid search to acquire."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from raspberry_pi.underwater_vision.hoop import Camera, HoopModel, rims, search_hoop  # noqa: E402
from raspberry_pi.underwater_vision.hoop_tracker import HoopTracker  # noqa: E402

COLORS = dict(confirmed=(0, 255, 0), candidate=(0, 200, 255))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='new directory')
    parser.add_argument('--focal', type=float, default=980, help='pixels; uncalibrated, so range is not metric')
    parser.add_argument('--search-every', type=int, default=10, help='frames between grid searches while lost')
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    capture = cv2.VideoCapture(str(args.video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 10.
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    camera, model = Camera(args.focal, args.focal, size[0] / 2, size[1] / 2, size), HoopModel()
    tracker, index, counts = HoopTracker(camera, model), 0, {}
    writer = cv2.VideoWriter(str(args.output / 'hoop-pose.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    with (args.output / 'observations.jsonl').open('w') as log:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            start = None
            if tracker.pose is None and index % args.search_every == 0:
                found = search_hoop(image, camera, model)
                start = found.pose if found is not None and found.axis_valid else None
            result = tracker.update(image, index / fps, start)
            counts[result.state] = counts.get(result.state, 0) + 1
            fit = result.fit
            log.write(json.dumps(dict(frame=index, state=result.state, phase=result.phase, pose=None if fit is None else dict(
                center=fit.pose.center, yaw=fit.pose.yaw, elevation=fit.pose.elevation), metric_valid=bool(fit and fit.metric_valid),
                support=fit and fit.visible_support, rms_px=fit and fit.rms_px, acquired=start is not None)) + '\n')
            if fit is not None:
                for points in rims(fit.pose.vector(), model):
                    cv2.polylines(image, [np.round(camera.project(points)).astype(np.int32)], True, COLORS[result.state], 3)
            cv2.putText(image, f'{index} {result.state} {result.phase}' + (f' yaw {fit.pose.yaw:.0f}' if fit else ''),
                        (10, size[1] - 15), 0, 1, (0, 255, 255), 2)
            writer.write(image)
            index += 1
    writer.release()
    summary = dict(frames=index, states=counts, focal_px=args.focal, note='Uncalibrated. Counts are availability, not accuracy.')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
