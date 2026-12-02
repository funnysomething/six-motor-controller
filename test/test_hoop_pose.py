"""Cylinder hoop pose on ray-traced images with exact ground truth."""

import math
import unittest

import cv2
import numpy as np

from raspberry_pi.underwater_vision.hoop import (Camera, FitConfig, HoopModel, HoopPose, axis_error_deg, far_rim_visible,
                                                 fit_hoop, rims)
from raspberry_pi.underwater_vision.hoop_tracker import HoopTracker
from scripts.vision.hoop_synthetic import perturb, render

CAMERA = Camera(490, 490, 320, 240, (640, 480), calibration_id='test')
POSE = HoopPose((.03, -.02, .6), 25., 5.)


def fitted(pose=POSE, start=None, camera=CAMERA, **options):
    image = render(pose, CAMERA, rng=np.random.default_rng(1), **options)
    return fit_hoop(image, start or HoopPose((.035, -.015, .62), pose.yaw + 5, pose.elevation - 3), camera)


class HoopGeometryTests(unittest.TestCase):
    def test_rims_are_radius_from_axis_and_depth_apart(self):
        near, far = rims(POSE.vector(), HoopModel())
        np.testing.assert_allclose(far.mean(0) - near.mean(0), .110 * POSE.axis, atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(near - near.mean(0), axis=1), .1524, atol=1e-9)
        self.assertLess(near[:, 2].mean(), far[:, 2].mean())

    def test_mirrored_pose_is_involution_and_differs(self):
        self.assertGreater(axis_error_deg(POSE, POSE.mirrored()), 20)
        self.assertLess(axis_error_deg(POSE, POSE.mirrored().mirrored()), 1e-4)

    def test_far_rim_is_seen_through_opening_head_on_and_partly_hidden_obliquely(self):
        for yaw, low, high in ((0, 1., 1.), (60, .3, .95)):
            vector = HoopPose((0, 0, .7), yaw, 0).vector()
            visible = far_rim_visible(rims(vector, HoopModel())[1], vector, HoopModel()).mean()
            self.assertTrue(low <= visible <= high, visible)


class HoopFitTests(unittest.TestCase):
    def test_recovers_signed_yaw_on_both_sides(self):
        for yaw in (-35., -12., 12., 35.):
            with self.subTest(yaw=yaw):
                pose = HoopPose((.03, -.02, .6), yaw, 4.)
                fit = fitted(pose)
                self.assertTrue(fit.accepted and fit.axis_valid, fit.reasons)
                self.assertLess(axis_error_deg(fit.pose, pose), 1.5)
                self.assertEqual(math.copysign(1, fit.pose.yaw), math.copysign(1, yaw))
                self.assertLess(np.linalg.norm(np.subtract(fit.pose.center, pose.center)), .01)

    def test_recovers_clipped_hoop(self):
        pose = HoopPose((.13, .08, .5), 30., 0.)
        fit = fitted(pose, HoopPose((.135, .085, .52), 34., 2.))
        self.assertTrue(fit.accepted, fit.reasons)
        self.assertLess(fit.near_arc, 1.)
        self.assertLess(axis_error_deg(fit.pose, pose), 3)

    def test_mostly_out_of_frame_hoop_is_accepted_and_axis_trusted_only_with_long_arcs(self):
        # Centre at the frame corner: under 40% of the near rim is visible.
        pose = HoopPose((.33, .2, .55), 30., 3.)
        fit = fitted(pose, HoopPose((.335, .205, .56), 34., 5.))
        self.assertTrue(fit.accepted, fit.reasons)
        self.assertLess(fit.near_arc, .4)
        self.assertLess(np.linalg.norm(np.subtract(fit.pose.center, pose.center)), .015)
        if fit.axis_valid:
            self.assertLess(axis_error_deg(fit.pose, pose), 2)
        strict = FitConfig(min_axis_near_span=.99)
        image = render(pose, CAMERA, rng=np.random.default_rng(1))
        short = fit_hoop(image, HoopPose((.335, .205, .56), 34., 5.), CAMERA, config=strict)
        self.assertTrue(short.accepted and not short.axis_valid)
        self.assertIn('axis_uncertain', short.reasons)

    def test_hoop_darker_or_brighter_than_wall(self):
        for color in ((110, 115, 108), (238, 240, 239)):
            with self.subTest(color=color):
                fit = fitted(inside=color, outside=color, cluttered=False, shading=.03)
                self.assertTrue(fit.accepted, fit.reasons)
                self.assertLess(axis_error_deg(fit.pose, POSE), 2)

    def test_no_hoop_blank_and_colored_bands_are_not_accepted(self):
        for options in (dict(hoop=False), dict(hoop=False, cluttered=False)):
            fit = fitted(**options)
            self.assertFalse(fit is not None and fit.accepted)
        fit = fitted(inside=(40, 30, 210), outside=(40, 30, 210))
        self.assertFalse(fit.accepted)
        self.assertIn('not_paper', fit.reasons)
        self.assertIsNone(fit_hoop(np.full((480, 640, 3), 128, np.uint8), POSE, CAMERA))

    def test_nearly_edge_on_is_rejected(self):
        pose = HoopPose((0., 0., .7), 80., 0.)
        fit = fitted(pose, HoopPose((0., 0., .71), 79., 0.))
        self.assertFalse(fit is not None and fit.accepted)

    def test_uncalibrated_camera_is_not_metric_and_size_is_checked(self):
        self.assertFalse(fitted(camera=Camera(490, 490, 320, 240, (640, 480))).metric_valid)
        self.assertTrue(fitted().metric_valid)
        with self.assertRaises(ValueError):
            fit_hoop(np.zeros((100, 100, 3), np.uint8), POSE, CAMERA)


class HoopTrackerTests(unittest.TestCase):
    def frame(self, k, **options):
        pose = HoopPose((.03 + .004 * k, -.02, .6 - .004 * k), 25. - k, 5.)
        return pose, render(pose, CAMERA, rng=np.random.default_rng(4), **options)

    def test_confirms_after_three_frames_then_follows(self):
        tracker, states = HoopTracker(CAMERA), []
        for k in range(6):
            pose, image = self.frame(k)
            result = tracker.update(image, k * .1, perturb(np.random.default_rng(2), pose, .5) if k == 0 else None)
            states.append(result.state)
            self.assertLess(axis_error_deg(result.fit.pose, pose), 2)
        self.assertEqual(states, ['candidate', 'candidate'] + ['confirmed'] * 4)

    def test_blank_frame_loses_hoop_and_does_not_coast(self):
        tracker = HoopTracker(CAMERA)
        for k in range(4):
            pose, image = self.frame(k)
            tracker.update(image, k * .1, pose if k == 0 else None)
        result = tracker.update(np.full((480, 640, 3), 128, np.uint8), .4)
        self.assertEqual((result.state, result.phase, result.fit), ('unknown', 'LOST', None))
        self.assertEqual(tracker.update(self.frame(5)[1], .5).phase, 'SEARCH')

    def test_gap_and_bad_time(self):
        tracker = HoopTracker(CAMERA)
        pose, image = self.frame(0)
        tracker.update(image, 0., pose)
        self.assertEqual(tracker.update(image, 1.).state, 'unknown')
        for value in (1., float('nan')):
            with self.assertRaises(ValueError):
                tracker.update(image, value)


if __name__ == '__main__':
    unittest.main()
