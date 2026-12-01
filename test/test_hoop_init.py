"""Region masks to a solver start, and the segmentation scorer."""

import unittest

import cv2
import numpy as np

from raspberry_pi.underwater_vision.hoop import Camera, HoopPose, axis_error_deg
from scripts.vision.evaluate_seg import box_iou, mask_iou, match
from scripts.vision.hoop_init import rim_points, start_pose
from scripts.vision.hoop_labels import hoop_masks

CAMERA = Camera(490, 490, 320, 240, (640, 480))


class StartTests(unittest.TestCase):
    def test_masks_give_a_start_near_the_true_pose(self):
        for pose in (HoopPose((.03, -.02, .6), 25., 5.), HoopPose((-.05, 0, .55), -45., 0.), HoopPose((0, 0, .7), 5., -4.),
                     HoopPose((.13, .08, .5), 30., 0.)):
            with self.subTest(pose=pose):
                masks = hoop_masks(pose, .11, CAMERA)
                found = start_pose(masks['hoop_inside'], masks['hoop_outside'], masks['hoop_opening'], CAMERA)
                self.assertIsNotNone(found)
                self.assertLess(axis_error_deg(found[0], pose), 10)
                self.assertLess(np.linalg.norm(np.subtract(found[0].center, pose.center)), .06)

    def test_coarse_network_like_masks_still_start(self):
        pose = HoopPose((.03, -.02, .6), 30., 3.)
        coarse = {}
        for name, mask in hoop_masks(pose, .11, CAMERA).items():
            small = cv2.resize(mask.astype(np.float32), (160, 120), interpolation=cv2.INTER_AREA)
            coarse[name] = cv2.resize(small, (640, 480)) > .5
        found = start_pose(coarse['hoop_inside'], coarse['hoop_outside'], coarse['hoop_opening'], CAMERA)
        self.assertLess(axis_error_deg(found[0], pose), 10)

    def test_empty_partial_or_frame_edge_regions_give_no_start(self):
        blank = np.zeros((480, 640), bool)
        self.assertIsNone(start_pose(blank, blank, blank, CAMERA))
        strip = blank.copy()
        strip[100:140, 100:500] = True
        self.assertIsNone(start_pose(strip, blank, blank, CAMERA))
        near, far = rim_points(*(np.ones((480, 640), bool) if k == 0 else blank for k in range(3)))
        self.assertEqual((len(near), len(far)), (0, 0))


class ScorerTests(unittest.TestCase):
    def test_match_is_one_to_one(self):
        a, b = (0, 0, 10, 10), (100, 100, 110, 110)
        self.assertEqual(match([a, b], [a, a], box_iou), (1, 1, 1))
        self.assertEqual(match([], [a], box_iou), (0, 0, 1))
        self.assertEqual(match([a], [], box_iou), (0, 1, 0))

    def test_mask_iou(self):
        a = np.zeros((4, 4), bool)
        a[:2] = True
        self.assertEqual(mask_iou(a, a), 1.)
        self.assertEqual(mask_iou(a, ~a), 0.)


if __name__ == '__main__':
    unittest.main()
