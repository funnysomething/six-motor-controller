"""IMX500 segmentation decoding and the Pi pipeline, without a camera."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from raspberry_pi import imx500_seg
from raspberry_pi.underwater_vision.segmentation import CLASSES, decode, largest_hoop


def outputs(*objects, input_size=(640, 480)):
    """Fake network outputs. Prototype 0 is +1 everywhere; a coefficient of 1 fills the box, -1 empties it."""
    w, h = input_size
    protos = np.zeros((32, h // 4, w // 4), np.float32)
    protos[0] = 1
    boxes = np.array([o[0] for o in objects] or np.zeros((0, 4)), np.float32)
    scores = np.array([o[1] for o in objects], np.float32)
    classes = np.array([o[2] for o in objects], np.float32)
    coefficients = np.zeros((len(objects), 32), np.float32)
    coefficients[:, 0] = [o[3] if len(o) > 3 else 1 for o in objects]
    return [boxes[None], scores[None], classes[None], coefficients[None], protos[None]]


class DecodeTests(unittest.TestCase):
    def test_box_and_mask_scale_from_input_to_frame(self):
        found = decode(outputs(((64, 48, 320, 240), .9, 0)), (640, 480), (1280, 960))
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].name, 'testudo')
        self.assertEqual(found[0].box, (128., 96., 640., 480.))
        ys, xs = np.nonzero(found[0].mask)
        self.assertEqual((xs.min(), ys.min(), xs.max(), ys.max()), (128, 96, 639, 479))

    def test_threshold_order_negative_mask_and_bad_class(self):
        found = decode(outputs(((0, 0, 100, 100), .3, 1), ((0, 0, 100, 100), .8, 3), ((0, 0, 100, 100), .7, 2),
                               ((0, 0, 100, 100), .95, 1, -1), ((0, 0, 100, 100), .9, 9)), (640, 480), (640, 480))
        self.assertEqual([d.name for d in found], ['hoop_opening', 'hoop_outside'])

    def test_unbatched_and_empty_outputs(self):
        self.assertEqual(decode([o[0] for o in outputs()], (640, 480), (640, 480)), [])
        self.assertEqual(len(decode([o[0] for o in outputs(((0, 0, 64, 64), .9, 0))], (640, 480), (640, 480))), 1)

    def test_rejects_wrong_layout(self):
        with self.assertRaises(ValueError):
            decode(outputs(((0, 0, 9, 9), .9, 0))[:4], (640, 480), (640, 480))
        bad = outputs(((0, 0, 9, 9), .9, 0))
        bad[3] = bad[3][:, :, :16]
        with self.assertRaises(ValueError):
            decode(bad, (640, 480), (640, 480))

    def test_largest_hoop_needs_inside_and_opening(self):
        inside = np.zeros((100, 100), bool)
        inside[20:80, 20:80] = True
        far = np.zeros_like(inside)
        far[0:5, 0:5] = True
        self.assertIsNone(largest_hoop([('hoop_inside', inside, .9)], inside.shape))
        regions = largest_hoop([('hoop_inside', inside, .9), ('hoop_opening', inside, .9),
                                ('hoop_outside', far, .9)], inside.shape)
        self.assertFalse(regions[1].any())  # the far region does not touch the hoop


class PipelineTests(unittest.TestCase):
    def test_statue_pair_becomes_real_and_reflection(self):
        image = np.full((960, 1280, 3), (190, 205, 195), np.uint8)
        image[300:500, 750:950] = (20, 30, 220)   # real: right, larger, saturated
        image[300:480, 300:480] = (60, 70, 200)   # left-wall image
        pipeline = imx500_seg.Pipeline((1280, 960), (640, 480))
        net = outputs(((375, 150, 475, 250), .9, 0), ((150, 150, 240, 240), .8, 0))
        for k in range(3):
            found, tracked, hoop, timing = pipeline.step(net, image, k * .1)
        labels = sorted(track.label for _, track in tracked)
        self.assertEqual(labels, ['real', 'reflection'])
        state = imx500_seg.record(found, tracked, hoop, timing, .2, 0)
        self.assertEqual(state['testudo']['state'], 'confirmed')
        self.assertEqual(state['testudo']['sources'], ['imx500_seg'])
        self.assertIn('decode_ms', state['timing_ms'])

    def test_missing_network_output_reports_nothing(self):
        image = np.zeros((960, 1280, 3), np.uint8)
        pipeline = imx500_seg.Pipeline((1280, 960), (640, 480), hoop=True)
        found, tracked, hoop, _ = pipeline.step(None, image, 0.)
        self.assertEqual((found, tracked, hoop.state), ([], [], 'unknown'))


class ArgumentTests(unittest.TestCase):
    def test_requires_model_43_frame_and_matching_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, labels = root / 'network.rpk', root / 'labels.txt'
            model.touch()
            labels.write_text('\n'.join(CLASSES) + '\n')
            args = imx500_seg.parse_args(['--model', str(model), '--labels', str(labels), '--log', str(root / 'a.jsonl')])
            self.assertEqual((args.width, args.height), (1280, 960))
            for extra in (['--width', '1280', '--height', '720'], ['--model', str(root / 'missing.rpk')]):
                with self.assertRaises(SystemExit):
                    imx500_seg.parse_args(['--model', str(model), '--log', str(root / 'b.jsonl'), *extra])
            labels.write_text('testudo\n')
            with self.assertRaises(SystemExit):
                imx500_seg.parse_args(['--model', str(model), '--labels', str(labels), '--log', str(root / 'c.jsonl')])


if __name__ == '__main__':
    unittest.main()
