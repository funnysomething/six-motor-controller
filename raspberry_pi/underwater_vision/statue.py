"""Colour proposals for the red Testudo statue. A proposal may be a reflection."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class StatueConfig:
    process_width: int = 640
    hue_low_max: int = 9
    hue_high_min: int = 174
    saturation_min: int = 150
    value_min: int = 60
    min_area_fraction: float = .0035
    min_fill: float = .45
    border_px: int = 2

    def __post_init__(self):
        if self.process_width < 160 or not 0 < self.min_area_fraction < 1 or not 0 < self.min_fill <= 1:
            raise ValueError('process_width >= 160 and fractions in (0, 1] required')
        if not (0 <= self.hue_low_max < self.hue_high_min <= 179 and
                0 <= self.saturation_min <= 255 and 0 <= self.value_min <= 255):
            raise ValueError('Invalid HSV limits')


@dataclass(frozen=True)
class Blob:
    """Box in source pixels. clipped holds the frame sides the blob touches."""
    box: tuple
    area: float
    saturation: float
    clipped: frozenset

    @property
    def width(self):
        return self.box[2] - self.box[0]

    @property
    def height(self):
        return self.box[3] - self.box[1]

    @property
    def center(self):
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2


def red_mask(bgr, config=StatueConfig()):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    low = (0, config.saturation_min, config.value_min)
    mask = cv2.inRange(hsv, low, (config.hue_low_max, 255, 255))
    mask |= cv2.inRange(hsv, (config.hue_high_min,) + low[1:], (179, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), hsv


def detect_statues(image, config=StatueConfig()):
    """Return red blobs, largest first. Coordinates are in the input image."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected a uint8 BGR image')
    height, width = image.shape[:2]
    scale = min(1., config.process_width / width)
    small = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    mask, hsv = red_mask(small, config)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    blobs = []
    for index in range(1, count):
        x, y, bw, bh, area = (int(v) for v in stats[index])
        if area < config.min_area_fraction * w * h or area < config.min_fill * bw * bh:
            continue
        part = labels[y:y + bh, x:x + bw] == index
        clipped = frozenset(side for side, touch in (
            ('left', x <= config.border_px), ('top', y <= config.border_px),
            ('right', x + bw >= w - config.border_px), ('bottom', y + bh >= h - config.border_px)) if touch)
        sx, sy = width / w, height / h
        blobs.append(Blob((x * sx, y * sy, (x + bw) * sx, (y + bh) * sy), area * sx * sy,
                          float(hsv[y:y + bh, x:x + bw, 1][part].mean()), clipped))
    return sorted(blobs, key=lambda blob: -blob.area)


def blobs_from_masks(masks, image, border_px=3):
    """Blobs from segmentation masks (bool, image-sized), largest first.

    Saturation is the median over the mask, so shaded faces the model includes do not
    swamp it. The same pair rules and tracker then apply as for colour blobs.
    """
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected a uint8 BGR image')
    height, width = image.shape[:2]
    blobs = []
    for mask in masks:
        if mask.shape != (height, width):
            raise ValueError('Mask and image sizes differ')
        rows = np.flatnonzero(mask.any(1))
        if not len(rows):
            continue
        cols = np.flatnonzero(mask.any(0))
        x0, y0, x1, y1 = int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1
        # Only the mask's bounding box is searched and converted: the same pixels in the same order as
        # the whole frame, at a fraction of the cost.
        ys, xs = np.nonzero(mask[y0:y1, x0:x1])
        saturation = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)[..., 1]
        clipped = frozenset(side for side, touch in (
            ('left', x0 <= border_px), ('top', y0 <= border_px),
            ('right', x1 >= width - border_px), ('bottom', y1 >= height - border_px)) if touch)
        blobs.append(Blob((float(x0), float(y0), float(x1), float(y1)), float(len(xs)),
                          float(np.median(saturation[ys, xs])), clipped))
    return sorted(blobs, key=lambda blob: -blob.area)
