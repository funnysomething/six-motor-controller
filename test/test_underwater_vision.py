"""Hardware-free statue detection, reflection geometry and tracking tests."""

import json
import math
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from raspberry_pi.underwater_vision import (Blob, StatueTracker, TankModel, TrackerConfig, VehiclePose,
                                            blobs_from_masks, classify_pairs, detect_statues)
from raspberry_pi.underwater_vision.reflections import (REAL, REFLECTION, UNDECIDED, locate, range_from_height)
from raspberry_pi.underwater_vision.state import health, vision_state
from scripts.vision.statue_replay import evaluate, replay


def blob(x, y=300, size=100, saturation=205, clipped=()):
    return Blob((x, y, x + size, y + size), size * size, saturation, frozenset(clipped))


def scene(*boxes, color=(20, 30, 220)):
    image = np.full((960, 1280, 3), (190, 205, 195), np.uint8)
    for x, y, w, h in boxes:
        cv2.rectangle(image, (x, y), (x + w, y + h), color, -1)
    return image


class DetectionTests(unittest.TestCase):
    def test_finds_red_box_and_maps_to_source_pixels(self):
        found = detect_statues(scene((500, 400, 200, 180)))
        self.assertEqual(len(found), 1)
        np.testing.assert_allclose(found[0].box, (500, 400, 701, 581), atol=5)
        self.assertFalse(found[0].clipped)

    def test_reports_each_clipped_side(self):
        self.assertEqual(detect_statues(scene((0, 0, 200, 180)))[0].clipped, {'left', 'top'})
        self.assertEqual(detect_statues(scene((1080, 780, 200, 180)))[0].clipped, {'right', 'bottom'})

    def test_ignores_magenta_plants_blue_wall_and_specks(self):
        for color in ((150, 20, 160), (140, 40, 10)):
            self.assertEqual(detect_statues(scene((300, 300, 300, 300), color=color)), [])
        self.assertEqual(detect_statues(scene((300, 300, 20, 20))), [])

    def test_rejects_invalid_image(self):
        for bad in (None, np.zeros((10, 10), np.uint8), np.zeros((10, 10, 3), float)):
            with self.assertRaises(ValueError):
                detect_statues(bad)


class MaskBlobTests(unittest.TestCase):
    def test_mask_gives_box_area_saturation_and_clipping(self):
        image = scene((500, 400, 200, 180))
        inner = np.zeros(image.shape[:2], bool)
        inner[400:581, 500:701] = True
        edge = np.zeros(image.shape[:2], bool)
        edge[0:100, 1200:1280] = True
        found = blobs_from_masks([edge, inner, np.zeros_like(inner)], image)
        self.assertEqual(len(found), 2)
        self.assertEqual(found[0].box, (500., 400., 701., 581.))
        self.assertEqual(found[0].area, 201 * 181)
        self.assertGreater(found[0].saturation, 150)
        self.assertFalse(found[0].clipped)
        self.assertEqual(found[1].clipped, {'top', 'right'})

    def test_mask_pair_goes_through_pair_rule(self):
        image = scene((750, 300, 200, 200))
        image[300:480, 300:480] = (60, 70, 200)  # duller, smaller image on the left
        real, mirror = (np.zeros(image.shape[:2], bool) for _ in range(2))
        real[300:501, 750:951] = True
        mirror[300:480, 300:480] = True
        found = blobs_from_masks([real, mirror], image)
        self.assertEqual(classify_pairs(found), [REAL, REFLECTION])

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            blobs_from_masks([], np.zeros((10, 10), np.uint8))
        with self.assertRaises(ValueError):
            blobs_from_masks([np.ones((5, 5), bool)], np.zeros((10, 10, 3), np.uint8))


class PairTests(unittest.TestCase):
    def test_right_saturated_larger_is_real(self):
        self.assertEqual(classify_pairs([blob(700, size=110), blob(300, saturation=186)]), [REAL, REFLECTION])

    def test_lone_statue_stays_undecided(self):
        self.assertEqual(classify_pairs([blob(700)]), [UNDECIDED])

    def test_larger_clipped_reflection_is_not_called_real(self):
        # Frame 590: the real statue is a clipped sliver with inverted saturation.
        real, image = blob(1180, size=100, saturation=182, clipped=['right', 'bottom']), blob(300, size=130, saturation=203)
        self.assertEqual(classify_pairs([image, real]), [UNDECIDED, UNDECIDED])

    def test_top_clipped_pair_may_be_surface_images(self):
        # Frames 393 and 397: both boxes are surface images.
        self.assertEqual(classify_pairs([blob(800, 0, saturation=190, clipped=['top']), blob(300, 60, saturation=164)]),
                         [UNDECIDED, UNDECIDED])

    def test_disagreeing_size_or_row_is_undecided(self):
        self.assertEqual(classify_pairs([blob(700, size=80), blob(300, size=100, saturation=186)]), [UNDECIDED] * 2)
        self.assertEqual(classify_pairs([blob(700, 100), blob(300, 500, saturation=186)]), [UNDECIDED] * 2)

    def test_conflicting_votes_are_undecided(self):
        labels = classify_pairs([blob(1000, saturation=220), blob(600, saturation=205), blob(200, saturation=190)])
        self.assertEqual(labels, [REAL, UNDECIDED, REFLECTION])


class TankGeometryTests(unittest.TestCase):
    pose = VehiclePose(.5, .5, .45, heading_sigma=2., position_sigma=.02)

    def test_locate_axes_heading_pitch_and_roll(self):
        np.testing.assert_allclose(locate((0, 0, 1), 1, self.pose), (1.5, .5, .45))
        np.testing.assert_allclose(locate((1, 0, 0), .2, self.pose), (.5, .7, .45), atol=1e-9)
        np.testing.assert_allclose(locate((0, 1, 0), .2, self.pose), (.5, .5, .25), atol=1e-9)
        np.testing.assert_allclose(locate((0, 0, 1), .2, VehiclePose(.5, .5, .45, heading=90)), (.5, .7, .45), atol=1e-9)
        np.testing.assert_allclose(locate((0, 0, 1), .2, VehiclePose(.5, .5, .45, pitch=90)), (.5, .5, .65), atol=1e-9)
        np.testing.assert_allclose(locate((1, 0, 0), .2, VehiclePose(.5, .5, .45, roll=90)), (.5, .5, .25), atol=1e-9)

    def test_mirror_image_is_always_farther_than_object(self):
        tank, rng = TankModel(), np.random.default_rng(2)
        for _ in range(500):
            camera, target = rng.uniform(.02, .89, (2, 3))
            for plane in ('left', 'floor', 'surface'):
                self.assertGreater(math.dist(camera, tank.mirror(target, plane)), math.dist(camera, target))

    def test_inside_is_real_outside_is_reflection_boundary_is_undecided(self):
        tank, target = TankModel(), (1.2, .45, .45)
        self.assertEqual(tank.classify(target, self.pose, .7, .03)[0], REAL)
        for plane in ('left', 'floor', 'surface'):
            image = tank.mirror(target, plane)
            label, reason = tank.classify(image, self.pose, math.dist(image, (.5, .5, .45)), .03)
            self.assertEqual((label, reason), (REFLECTION, f'beyond_{plane}'))
        self.assertEqual(tank.classify((1.2, .02, .45), self.pose, .8, .03)[0], UNDECIDED)

    def test_poor_heading_withholds_decision(self):
        loose = VehiclePose(.5, .5, .45, heading_sigma=25.)
        self.assertEqual(TankModel().classify((1.2, .3, .45), loose, .75, .03)[0], UNDECIDED)

    def test_range_from_height(self):
        self.assertAlmostEqual(range_from_height(149.352, 980), 1.0, places=4)
        with self.assertRaises(ValueError):
            range_from_height(0, 980)


class TrackerTests(unittest.TestCase):
    pair = [blob(700, size=110), blob(300, saturation=186)]

    def test_needs_repeated_votes_then_follows_lone_statue(self):
        tracker = StatueTracker()
        tracker.update(self.pair, 0.)
        self.assertIsNone(tracker.target(0.))
        tracker.update(self.pair, .1)
        self.assertEqual(tracker.target(.1).blob.center, self.pair[0].center)
        tracker.update([blob(715, size=110)], .2)
        self.assertIsNotNone(tracker.target(.2))

    def test_reflection_alone_is_never_the_target(self):
        tracker = StatueTracker()
        for k in range(3):
            tracker.update(self.pair, k * .1)
        for k in range(3, 8):
            tracker.update([self.pair[1]], k * .1)
            self.assertIsNone(tracker.target(k * .1))

    def test_contradiction_removes_confirmation(self):
        tracker = StatueTracker()
        for k in range(3):
            tracker.update([self.pair[0]], k * .1, [REAL])
        self.assertIsNotNone(tracker.target(.2))
        tracker.update([self.pair[0]], .3, [REFLECTION])
        self.assertIsNone(tracker.target(.3))

    def test_stale_lost_and_far_objects_are_not_targets(self):
        tracker = StatueTracker()
        for k in range(3):
            tracker.update([self.pair[0]], k * .1, [REAL])
        self.assertIsNone(tracker.target(.5))
        tracker.update([], .3)
        self.assertIsNone(tracker.target(.3))
        tracker.update([blob(200, size=110)], .4)
        self.assertIsNone(tracker.target(.4))

    def test_two_confirmed_objects_are_ambiguous(self):
        tracker = StatueTracker()
        for k in range(3):
            tracker.update([blob(700), blob(300)], k * .1, [REAL, REAL])
        self.assertIsNone(tracker.target(.2))
        state = vision_state([(t.blob, t) for t in tracker.tracks], 0, 0)
        self.assertEqual(state['testudo']['state'], 'undecided')

    def test_rejects_bad_time_and_config(self):
        tracker = StatueTracker()
        tracker.update([], 1.)
        for value in (1., .5, float('nan')):
            with self.assertRaises(ValueError):
                tracker.update([], value)
        with self.assertRaises(ValueError):
            TrackerConfig(confirm_votes=0)


class StateAndReplayTests(unittest.TestCase):
    def test_state_expires_and_invents_no_geometry(self):
        tracker = StatueTracker()
        for k in range(3):
            tracked = tracker.update(TrackerTests.pair, k * .1)
        state = json.loads(json.dumps(vision_state(tracked, 10**9, 10**9 + 5, image_health=health(scene())), allow_nan=False))
        self.assertEqual(state['expires_ns'], 1_200_000_000)
        self.assertEqual((state['testudo']['state'], state['testudo']['reflections']), ('confirmed', 1))
        self.assertIsNone(state['testudo']['range_m'])
        self.assertEqual(state['hoop']['state'], 'unknown')
        self.assertFalse(state['hoop']['axis_valid'])
        self.assertEqual(vision_state([], 0, 0)['testudo']['state'], 'unknown')

    def test_evaluator_counts_wrong_confirmation(self):
        row = dict(testudo=dict(state='confirmed', box_px=[0, 0, 10, 10]), blobs=[dict(box=[0, 0, 10, 10], label='real')])
        result = evaluate([row], dict(frames=[dict(frame=0, real_box=None)]))
        self.assertEqual((result['confirmed_wrong'], result['reflection_called_real']), (1, 1))
        result = evaluate([row], dict(frames=[dict(frame=0, real_box=[0, 0, 10, 10])]))
        self.assertEqual((result['confirmed_correct'], result['confirmed_wrong']), (1, 0))

    def test_replay_synthetic_video(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'in.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (1280, 960))
            for _ in range(5):
                image = scene((700, 400, 200, 200))
                cv2.rectangle(image, (200, 400), (380, 580), (50, 60, 200), -1)
                writer.write(image)
            writer.release()
            rows, _ = replay(path, Path(directory) / 'out', save_video=False)
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[0]['testudo']['state'], 'undecided')
            self.assertEqual(rows[-1]['testudo']['state'], 'confirmed')
            self.assertGreater(rows[-1]['testudo']['box_px'][0], 600)


if __name__ == '__main__':
    unittest.main()
