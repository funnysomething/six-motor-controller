"""Decide real / reflection / undecided from mirror geometry. Unknown beats wrong.

Tank frame, metres: X forward from the back wall, Y right from the left (mirror)
wall, Z up from the floor. Camera frame: x right, y down, z forward.
"""

from dataclasses import dataclass
import math

REAL, REFLECTION, UNDECIDED = 'real', 'reflection', 'undecided'


@dataclass(frozen=True)
class PairConfig:
    """A left-wall image appears left of its object at a similar height in the frame."""
    min_saturation_gap: float = 6.
    min_height_ratio: float = 1.
    min_vertical_overlap: float = .3
    min_separation: float = .2  # gap between boxes, in heights of the taller box


def classify_pairs(blobs, config=PairConfig()):
    """Return one label per blob, using only blobs in the same frame.

    Valid while the camera looks roughly along the tank with the mirror on its
    left. Any disagreement between cues leaves the pair undecided.
    """
    votes = [set() for _ in blobs]
    for i in range(len(blobs)):
        for j in range(i + 1, len(blobs)):
            right, left = (i, j) if blobs[i].center[0] > blobs[j].center[0] else (j, i)
            a, b = blobs[right], blobs[left]
            overlap = min(a.box[3], b.box[3]) - max(a.box[1], b.box[1])
            gap = a.box[0] - b.box[2]
            if (overlap < config.min_vertical_overlap * min(a.height, b.height) or
                    gap < config.min_separation * max(a.height, b.height)):
                continue
            if a.saturation - b.saturation < config.min_saturation_gap:
                continue  # slivers mix with their background, so saturation may invert
            if 'top' in a.clipped or 'top' in b.clipped:
                continue  # may both be surface images; needs attitude to tell
            if not a.clipped and not b.clipped and a.height < config.min_height_ratio * b.height:
                continue
            votes[right].add(REAL)
            votes[left].add(REFLECTION)
    return [next(iter(v)) if len(v) == 1 else UNDECIDED for v in votes]


@dataclass(frozen=True)
class VehiclePose:
    """Camera position in the tank and attitude in degrees.

    heading 0 looks along +X, positive turns right; pitch positive is nose up;
    roll positive is right side down.
    """
    x: float
    y: float
    z: float
    heading: float = 0.
    pitch: float = 0.
    roll: float = 0.
    position_sigma: float = .03
    heading_sigma: float = 5.


def range_from_height(height_px, focal_px, statue_height=.1524):
    """Range from silhouette height. Only meaningful for an unclipped, upright statue."""
    if height_px <= 0 or focal_px <= 0:
        raise ValueError('Positive height and focal length required')
    return focal_px * statue_height / height_px


def locate(ray, distance, pose):
    """Tank position of a point at distance along a camera-frame ray."""
    norm = math.sqrt(sum(v * v for v in ray))
    if norm <= 0 or distance <= 0:
        raise ValueError('Nonzero ray and positive distance required')
    right, forward, up = ray[0] / norm * distance, ray[2] / norm * distance, -ray[1] / norm * distance
    phi, theta, psi = (math.radians(v) for v in (pose.roll, pose.pitch, pose.heading))
    right, up = right * math.cos(phi) + up * math.sin(phi), -right * math.sin(phi) + up * math.cos(phi)
    forward, up = forward * math.cos(theta) - up * math.sin(theta), forward * math.sin(theta) + up * math.cos(theta)
    return (pose.x + forward * math.cos(psi) - right * math.sin(psi),
            pose.y + forward * math.sin(psi) + right * math.cos(psi), pose.z + up)


@dataclass(frozen=True)
class TankModel:
    length: float = 2.134
    width: float = .914
    water_depth: float = .914

    def mirror(self, point, plane):
        x, y, z = point
        if plane == 'left':
            return x, -y, z
        if plane == 'floor':
            return x, y, -z
        if plane == 'surface':
            return x, y, 2 * self.water_depth - z
        raise ValueError(f'Unknown mirror plane {plane}')

    def classify(self, point, pose, distance, range_sigma, sigmas=2.):
        """Return (label, reason). Inside or outside must be clear of the uncertainty."""
        heading = distance * math.radians(pose.heading_sigma)
        sigma = math.sqrt(pose.position_sigma ** 2 + heading ** 2 + range_sigma ** 2)
        x, y, z = point
        margins = dict(left=y, right=self.width - y, floor=z, surface=self.water_depth - z,
                       back=x, front=self.length - x)
        plane, worst = min(margins.items(), key=lambda item: item[1])
        if worst < -sigmas * sigma:
            return REFLECTION, f'beyond_{plane}'
        if worst > sigmas * sigma:
            return REAL, 'inside_water'
        return UNDECIDED, f'near_{plane}'
