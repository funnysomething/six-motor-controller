"""Decode the IMX500 segmentation outputs into frame-sized masks. Pure NumPy and OpenCV.

The exported YOLO11n-seg network (Ultralytics format="imx", nms=True) returns, per frame:
boxes (N, 4) xyxy in input-tensor pixels, scores (N,), classes (N,), mask coefficients (N, 32)
and prototypes (32, H/4, W/4). The camera scales the whole sensor into the input tensor, so with a
full-field ISP output the tensor and the frame cover the same scene and a resize maps one onto the other.
"""

from dataclasses import dataclass

import cv2
import numpy as np

CLASSES = ('testudo', 'hoop_inside', 'hoop_outside', 'hoop_opening')


@dataclass(frozen=True)
class Detection:
    name: str
    score: float
    box: tuple   # xyxy in frame pixels
    mask: np.ndarray  # bool, frame-sized


def decode(outputs, input_size, frame_size, conf=.4, names=CLASSES, class_conf=None):
    """outputs: [boxes, scores, classes, coefficients, protos], batch axis optional.

    input_size and frame_size are (width, height). class_conf maps a class name to its own score threshold;
    other classes use conf. Returns detections, highest score first.
    """
    if len(outputs) != 5:
        raise ValueError('Expected boxes, scores, classes, mask coefficients and prototypes')
    boxes, scores, classes, coefficients, protos = (np.asarray(o, np.float32) for o in outputs)
    if protos.ndim == 4:
        boxes, scores, classes, coefficients, protos = boxes[0], scores[0], classes[0], coefficients[0], protos[0]
    in_w, in_h = input_size
    out_w, out_h = frame_size
    if boxes.ndim != 2 or boxes.shape[1] != 4 or protos.ndim != 3 or coefficients.shape != (len(boxes), protos.shape[0]):
        raise ValueError('Output shapes do not match a YOLO segmentation export')
    thresholds = np.full(len(names), conf, np.float32)
    for name, value in (class_conf or {}).items():
        thresholds[names.index(name)] = value
    rows = np.clip(np.round(classes).astype(int), 0, len(names) - 1) if len(classes) else np.zeros(0, int)
    keep = np.flatnonzero(scores >= thresholds[rows])  # a class outside names is dropped below
    if not len(keep):
        return []
    logits = np.einsum('nc,chw->nhw', coefficients[keep], protos)
    sx, sy = out_w / in_w, out_h / in_h
    found = []
    for row, index in enumerate(keep):
        cls = int(round(float(classes[index])))
        if not 0 <= cls < len(names):
            continue
        x0, y0, x1, y1 = np.clip(boxes[index], 0, [in_w, in_h, in_w, in_h])
        if x1 <= x0 or y1 <= y0:
            continue
        # Same order as Ultralytics: upsample the logits, then keep only inside the box.
        mask = cv2.resize(logits[row], (out_w, out_h), interpolation=cv2.INTER_LINEAR) > 0  # sigmoid > 0.5
        box = (float(x0 * sx), float(y0 * sy), float(x1 * sx), float(y1 * sy))
        top, bottom, left, right = int(box[1]), int(np.ceil(box[3])), int(box[0]), int(np.ceil(box[2]))
        mask[:top] = False
        mask[bottom:] = False
        mask[:, :left] = False
        mask[:, right:] = False
        if mask.any():
            found.append(Detection(names[cls], float(scores[index]), box, mask))
    return sorted(found, key=lambda d: -d.score)


def largest_hoop(found, shape):
    """The biggest hoop interior and the outside and opening regions touching it, or None."""
    regions = {c: [m for n, m, _ in found if n == c] for c in ('hoop_inside', 'hoop_outside', 'hoop_opening')}
    if not regions['hoop_inside'] or not regions['hoop_opening']:
        return None
    inside = max(regions['hoop_inside'], key=lambda m: m.sum())
    # Grow the interior by 12 px, working only in its bounding box plus that margin: the same pixels as
    # dilating the whole frame, since nothing outside the box can be reached.
    rows, cols = np.flatnonzero(inside.any(1)), np.flatnonzero(inside.any(0))
    empty = np.zeros(shape, bool)
    if not len(rows):  # an empty interior touches nothing
        return inside, empty, empty
    y0, x0 = max(int(rows[0]) - 12, 0), max(int(cols[0]) - 12, 0)
    y1, x1 = int(rows[-1]) + 13, int(cols[-1]) + 13
    grown = cv2.dilate(inside[y0:y1, x0:x1].astype(np.uint8), np.ones((25, 25), np.uint8)) > 0

    def near(name):
        return max((m for m in regions[name] if (m[y0:y1, x0:x1] & grown).any()), key=lambda m: m.sum(), default=empty)

    return inside, near('hoop_outside'), near('hoop_opening')
