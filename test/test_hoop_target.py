"""The 2D hoop target: opening centre, size and rim parallax from segmentation masks."""

import json
import unittest

import numpy as np

from raspberry_pi.underwater_vision.hoop_target import extract
from raspberry_pi.underwater_vision.segmentation import CLASSES, Detection, decode
from test.hoop_scene import RADIUS, render
from test.test_imx500_seg import outputs

SIZE = (1280, 960)
FOCAL = 965.0
HOOP = np.array([0.6, 0.0, 0.0])  # 0.6 m ahead, axis straight ahead (body X forward, Y starboard, Z down)
AXIS = (1.0, 0.0, 0.0)


def view(camera=(0.0, 0.0, 0.0), drop=()):
    found = render(camera, np.eye(3), HOOP, AXIS, FOCAL, SIZE)
    return [d for d in found if d.name not in drop]


class ExtractTest(unittest.TestCase):
    def test_on_the_axis(self):
        target = extract(view(), SIZE)
        self.assertEqual(target.source, 'opening')
        self.assertEqual(target.clipped, ())
        np.testing.assert_allclose(target.center_px, (640, 480), atol=2)
        np.testing.assert_allclose(target.parallax, (0, 0), atol=0.02)
        # The near rim is 0.545 m away: 2 * 965 * 0.1524 / 0.545 px across
        self.assertAlmostEqual(target.size, 2 * FOCAL * RADIUS / 0.545 / SIZE[0], delta=0.01)

    def test_parallax_is_the_offset_over_the_radius(self):
        for y, z in ((0.03, 0.0), (-0.05, 0.0), (0.0, 0.04), (0.03, -0.02)):
            with self.subTest(starboard=y, down=z):
                target = extract(view((0.0, y, z)), SIZE)
                np.testing.assert_allclose(target.parallax, (y / RADIUS, z / RADIUS), atol=0.02)

    def test_ring_hole_stands_in_for_a_missing_opening_class(self):
        target = extract(view((0.0, 0.02, 0.0), drop=('hoop_opening',)), SIZE)
        self.assertEqual(target.source, 'hole')
        self.assertAlmostEqual(target.parallax[0], 0.02 / RADIUS, delta=0.02)

    def test_band_alone_still_gives_a_bearing(self):
        found = view((0.0, 0.0, 0.0), drop=('hoop_opening',))
        band = found[0].mask.copy()
        band[:, 640:] = False  # the left half of the ring only: no enclosed hole
        target = extract([Detection('hoop_inside', .5, found[0].box, band)], SIZE)
        self.assertEqual(target.source, 'band')
        self.assertIsNone(target.opening_px)
        self.assertIsNone(target.parallax)

    def test_clipped_hoop_has_no_parallax(self):
        target = extract(view((0.33, 0.05, 0.0)), SIZE)  # 0.22 m from the near rim: over the frame
        self.assertTrue(target.clipped)
        self.assertIsNone(target.parallax)
        self.assertGreater(target.size, 1.0)

    def test_nothing_to_steer_on(self):
        self.assertIsNone(extract([], SIZE))
        statue = np.zeros(SIZE[::-1], bool)
        statue[400:600, 600:700] = True
        self.assertIsNone(extract([Detection('testudo', .9, (600, 400, 700, 600), statue)], SIZE))
        speck = np.zeros(SIZE[::-1], bool)
        speck[10:20, 10:20] = True
        self.assertIsNone(extract([Detection('hoop_inside', .9, (10, 10, 20, 20), speck)], SIZE))

    def test_message_form_is_json(self):
        data = extract(view((0.0, 0.03, 0.0)), SIZE).to_dict()
        self.assertEqual(json.loads(json.dumps(data))['source'], 'opening')
        self.assertEqual(len(data['outer_px']), 4)


    def test_ring_coverage_tells_a_full_ring_from_a_crescent(self):
        target = extract(view((0.0, 0.03, 0.0)), SIZE)
        self.assertGreaterEqual(target.ring_coverage, 0.9)
        found = view((0.0, 0.0, 0.0))
        band = [d for d in found if d.name != 'hoop_opening'][0]
        half = band.mask.copy()
        half[:, :640] = False  # only the starboard half of the band: the crescent of a view well off the axis
        crescent = [Detection(band.name, band.score, band.box, half)] + [d for d in found if d.name == 'hoop_opening']
        target = extract(crescent, SIZE)
        self.assertLess(target.ring_coverage, 0.75)
        self.assertEqual(json.loads(json.dumps(target.to_dict()))['ring_coverage'], round(target.ring_coverage, 3))

class ClassThresholdTest(unittest.TestCase):
    def test_hoop_classes_keep_weaker_masks(self):
        net = outputs(((0, 0, 100, 100), .3, 0), ((200, 200, 300, 300), .3, CLASSES.index('hoop_opening')))
        plain = decode(net, (640, 480), (640, 480), conf=.4)
        self.assertEqual(plain, [])
        hoop = {name: .25 for name in CLASSES[1:]}
        found = decode(net, (640, 480), (640, 480), conf=.4, class_conf=hoop)
        self.assertEqual([d.name for d in found], ['hoop_opening'])  # the statue still needs 0.4


if __name__ == '__main__':
    unittest.main()
