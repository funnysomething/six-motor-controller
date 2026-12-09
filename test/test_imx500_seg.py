"""IMX500 segmentation decoding and the Pi pipeline, without a camera."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from raspberry_pi import imx500_seg
from raspberry_pi.underwater_vision.segmentation import CLASSES, decode, largest_hoop


def outputs(*objects, input_size=(640, 480), mask_maps=32):
    """Fake network outputs. Prototype 0 is +1 everywhere; a coefficient of 1 fills the box, -1 empties it."""
    w, h = input_size
    protos = np.zeros((mask_maps, h // 4, w // 4), np.float32)
    protos[0] = 1
    boxes = np.array([o[0] for o in objects] or np.zeros((0, 4)), np.float32)
    scores = np.array([o[1] for o in objects], np.float32)
    classes = np.array([o[2] for o in objects], np.float32)
    coefficients = np.zeros((len(objects), mask_maps), np.float32)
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

    def test_eight_mask_maps_decode_the_same(self):
        objects = (((64, 48, 320, 240), .9, 0), ((300, 200, 600, 460), .7, 3))
        a = decode(outputs(*objects), (640, 480), (1280, 960))
        b = decode(outputs(*objects, mask_maps=8), (640, 480), (1280, 960))
        self.assertEqual([(d.name, d.box) for d in a], [(d.name, d.box) for d in b])
        self.assertTrue(all(np.array_equal(x.mask, y.mask) for x, y in zip(a, b)))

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


class HoopWorkerTests(unittest.TestCase):
    """The hoop process gives the same states as the inline tracker on the same frames."""

    def frames(self):
        from raspberry_pi.underwater_vision.hoop import Camera, HoopPose
        from raspberry_pi.underwater_vision.segmentation import Detection
        from scripts.vision.hoop_labels import hoop_masks
        from scripts.vision.hoop_synthetic import render
        camera = Camera(490, 490, 320, 240, (640, 480))
        for k in range(5):
            pose = HoopPose((.03 + .004 * k, -.02, .6 - .004 * k), 25. - k, 5.)
            masks = hoop_masks(pose, .11, camera) if k in (0, 3) else {}
            found = [Detection(name, .9, (0., 0., 1., 1.), mask) for name, mask in masks.items()]
            yield k * .1, render(pose, camera, rng=np.random.default_rng(4)), found

    def test_matches_inline_tracker(self):
        from raspberry_pi.underwater_vision.hoop import Camera, HoopModel
        from raspberry_pi.underwater_vision.hoop_tracker import HoopTracker
        tracker = HoopTracker(Camera(490, 490, 320, 240, (640, 480)), HoopModel())
        worker = imx500_seg.HoopWorker((640, 480), 980.)
        try:
            for t, image, found in self.frames():
                expected = imx500_seg.update_hoop(
                    tracker, image, t, imx500_seg.hoop_regions(found, (480, 640)) if tracker.pose is None else None)
                timing = {}
                self.assertTrue(worker.submit(image, found, t, timing))
                self.assertTrue(worker.collect(timing, wait=True))
                self.assertFalse(worker.collect(timing))  # one result per frame
                self.assertIn('hoop_ms', timing)
                got = worker.state
                self.assertEqual((worker.frame_t, got.state, got.phase), (t, expected.state, expected.phase))
                if expected.fit is None:
                    self.assertIsNone(got.fit)
                else:
                    self.assertTrue(np.array_equal(got.fit.pose.vector(), expected.fit.pose.vector()))
            self.assertEqual(got.state, 'confirmed')
        finally:
            worker.close()
        self.assertFalse(worker.process.is_alive())


class FakeCameraTests(unittest.TestCase):
    """The camera loop against stand-ins for Picamera2 and IMX500 (the real ones exist only on the Pi)."""

    def fake_modules(self, scaler_crop, frames):
        import types
        image = np.full((960, 1280, 3), (190, 205, 195), np.uint8)
        image[300:500, 750:950] = (20, 30, 220)
        net = outputs(((375, 150, 475, 250), .9, 0))

        class Request:
            def __init__(self, n):
                self.n = n

            def get_metadata(self):
                return dict(ScalerCrop=scaler_crop, SensorTimestamp=self.n * 66_000_000, n=self.n)

            def make_array(self, name):
                assert name == 'main'
                return image.copy()

            def release(self):
                pass

        class Picamera2:
            camera_properties = dict(ScalerCropMaximum=(0, 0, 4056, 3040))
            camera_controls = {}

            def __init__(self, num):
                self.n, self.config = 0, None

            def create_preview_configuration(self, **kwargs):
                return kwargs

            def configure(self, config):
                self.config = config

            def start(self):
                pass

            def stop(self):
                self.stopped = True

            def capture_request(self):
                self.n += 1
                if self.n > frames:
                    raise KeyboardInterrupt
                return Request(self.n)

        class IMX500:
            camera_num = 0

            def __init__(self, path):
                pass

            def get_input_size(self):
                return (640, 480)

            def show_network_fw_progress_bar(self):
                pass

            def get_outputs(self, metadata, add_batch=False):
                return None if metadata['n'] == 1 else net

        picamera2 = types.ModuleType('picamera2')
        picamera2.Picamera2 = Picamera2
        devices = types.ModuleType('picamera2.devices')
        devices.IMX500 = IMX500
        picamera2.devices = devices
        return {'picamera2': picamera2, 'picamera2.devices': devices}

    def run_fake(self, scaler_crop, frames=5, extra=()):
        import json
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'network.rpk').touch()
            args = imx500_seg.parse_args(['--model', str(root / 'network.rpk'), '--log', str(root / 'run.jsonl'),
                                          '--seconds', '30', '--video', str(root / 'run.mp4'), *extra])
            with patch.dict('sys.modules', self.fake_modules(scaler_crop, frames)):
                try:
                    code = imx500_seg.run(args)
                except KeyboardInterrupt:
                    code = 130
            lines = [json.loads(line) for line in (root / 'run.jsonl').read_text().splitlines()]
            return code, lines, (root / 'run.mp4').exists()

    def test_full_view_logs_every_frame(self):
        code, lines, video = self.run_fake((0, 0, 4056, 3040))
        self.assertEqual(code, 130)
        self.assertEqual(lines[0]['field_of_view']['status'], 'full')
        frames = lines[1:]
        self.assertEqual(len(frames), 5)
        self.assertEqual([f['network_output'] for f in frames], [False, True, True, True, True])
        self.assertEqual(frames[-1]['detections'][0]['name'], 'testudo')
        self.assertEqual(frames[-1]['detections'][0]['box_px'], [750., 300., 950., 500.])
        self.assertEqual(frames[-1]['schema_version'], 3)
        self.assertTrue(video)

    def test_timings_and_hoop_process(self):
        for extra in ((), ('--hoop',), ('--hoop', '--hoop-inline')):
            with self.subTest(extra=extra):
                code, lines, _ = self.run_fake((0, 0, 4056, 3040), frames=4, extra=extra)
                frames = lines[1:]
                self.assertEqual(len(frames), 4)
                for key in ('meta_ms', 'copy_ms', 'parse_ms', 'decode_ms', 'statue_ms', 'target_ms', 'video_wait_ms'):
                    self.assertIn(key, frames[-1]['timing_ms'])
                hoop_keys = set().union(*(f['timing_ms'] for f in frames)) & {'hoop_ms', 'hoop_send_ms'}
                if not extra:
                    self.assertEqual(hoop_keys, set())
                elif '--hoop-inline' in extra:
                    self.assertEqual(hoop_keys, {'hoop_ms'})
                    self.assertNotIn('frame_t', frames[-1]['hoop'])
                else:
                    self.assertIn('hoop_send_ms', hoop_keys)

    def test_log_has_controlsd_clock(self):
        import time
        before = time.monotonic()
        _, lines, _ = self.run_fake((0, 0, 4056, 3040), frames=3)
        for line in lines[1:]:
            self.assertGreaterEqual(line['t_mono'], round(before, 4) - 1e-4)
            self.assertLessEqual(line['t_mono'], time.monotonic())

    def test_stops_when_watched_process_ends(self):
        import subprocess
        import sys
        child = subprocess.Popen([sys.executable, '-c', 'pass'])
        child.wait()
        code, lines, video = self.run_fake((0, 0, 4056, 3040), frames=50, extra=('--watch-pid', str(child.pid)))
        self.assertEqual(code, 0)  # a clean stop with the video closed, not the fake camera running out
        self.assertEqual(len(lines) - 1, 1)
        self.assertTrue(video)
        self.assertTrue(imx500_seg.process_alive(os.getpid()))

    def test_publishes_statue_tracks_to_controlsd(self):
        from raspberry_pi.stabilization.runtime.vision_link import Inbox
        path = os.path.join(tempfile.mkdtemp(), 'v.sock')
        inbox = Inbox(path)
        try:
            _, lines, _ = self.run_fake((0, 0, 4056, 3040), frames=4, extra=('--publish', path))
            got = inbox.poll()
        finally:
            inbox.close()
        self.assertEqual(len(got), 4)
        self.assertEqual([m['t'] for m in got], [line['t_mono'] for line in lines[1:]])
        self.assertEqual(got[-1]['frame'], [1280, 960])
        self.assertEqual(got[-1]['tracks'][0]['box'], [750., 300., 950., 500.])
        self.assertIn('hoop_target', got[-1])  # null: this frame has a statue and no hoop
        self.assertIsNone(got[-1]['hoop_target'])
        self.assertIsNone(lines[-1]['hoop_target'])

    def test_frame_line_is_what_controlsd_waits_for(self):
        _, lines, _ = self.run_fake((0, 0, 4056, 3040), frames=3)
        import json
        self.assertIn(b'"network_output": true', json.dumps(lines[2]).encode())

    def test_cropped_view_stops_before_tracking(self):
        with self.assertRaises(RuntimeError):
            self.run_fake((1014, 760, 2028, 1520))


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
