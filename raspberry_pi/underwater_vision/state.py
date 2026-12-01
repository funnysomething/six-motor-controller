"""Versioned, expiring output. Never a motor command."""

import cv2

SCHEMA_VERSION = 3


def health(image, age_ms=0., dropped=0):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return dict(sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                saturated_frac=float((image.max(axis=2) >= 250).mean()), age_ms=float(age_ms), dropped=int(dropped))


def vision_state(tracked, capture_ns, publish_ns, expire_s=.2, image_health=None, calibration_id=None):
    """Testudo part of the state; the hoop stays unknown until it is implemented."""
    real = [blob for blob, track in tracked if track.label == 'real']
    reflections = sum(track.label == 'reflection' for _, track in tracked)
    if len(real) == 1:
        state, blob = 'confirmed', real[0]
    elif real or any(track.label == 'undecided' for _, track in tracked):
        state, blob = 'undecided', None
    else:
        state, blob = 'unknown', None
    testudo = dict(state=state, box_px=[float(v) for v in blob.box] if blob else None,
                   bearing_deg=None, range_m=None, range_sigma_m=None, tank_xyz_m=None,
                   clipped=bool(blob.clipped) if blob else False, sources=['red'] if tracked else [],
                   reflections=reflections)
    return dict(schema_version=SCHEMA_VERSION, t_capture_ns=int(capture_ns), t_publish_ns=int(publish_ns),
                expires_ns=int(capture_ns + expire_s * 1e9), calibration_id=calibration_id,
                vehicle_tank_xyz_m=None, testudo=testudo,
                hoop=dict(phase='SEARCH', state='unknown', center_m=None, axis=None, axis_valid=False),
                health=image_health)
