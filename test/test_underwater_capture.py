"""Recorder lifecycle and clean-stream separation without CSI hardware."""

import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.request import urlopen
import threading

import numpy as np

from raspberry_pi import underwater_capture as capture
from raspberry_pi.hoop_vision import replay


class CaptureTests(unittest.TestCase):
    def test_10fps_conversion_failure_keeps_master(self):
        import subprocess
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'clean.mp4').write_bytes(b'master')
            with patch.object(capture.subprocess, 'run', side_effect=subprocess.CalledProcessError(1, 'ffmpeg')):
                with self.assertRaisesRegex(RuntimeError, 'Master clean.mp4 is retained'):
                    capture.make_10fps_copy(root)
            self.assertEqual((root / 'clean.mp4').read_bytes(), b'master')
            self.assertFalse((root / 'clean-10fps.mp4').exists())

    @unittest.skipUnless(capture.shutil.which('ffmpeg'), 'FFmpeg is required for real video conversion')
    def test_real_video_copy_is_10fps_at_normal_speed(self):
        import cv2
        import subprocess
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-f', 'lavfi',
                            '-i', 'testsrc=size=320x240:rate=30', '-t', '2', '-pix_fmt', 'yuv420p',
                            str(root / 'clean.mp4')], check=True)
            capture.make_10fps_copy(root)
            for filename, expected_fps, expected_frames in [('clean.mp4', 30, 60), ('clean-10fps.mp4', 10, 20)]:
                video = cv2.VideoCapture(str(root / filename))
                try:
                    self.assertTrue(video.isOpened())
                    self.assertAlmostEqual(video.get(cv2.CAP_PROP_FPS), expected_fps, places=2)
                    self.assertEqual(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), expected_frames)
                    decoded = 0
                    while video.read()[0]:
                        decoded += 1
                    self.assertEqual(decoded, expected_frames)
                finally:
                    video.release()

    def test_browser_status_withholds_expired_acceptance(self):
        preview = capture.Preview()
        preview.publish(b'jpeg', {'decision': 'accepted', 'sensor_age_s': .25})
        server = capture.ThreadingHTTPServer(('127.0.0.1', 0), preview.handler())
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f'http://127.0.0.1:{server.server_port}/status', timeout=2) as response:
                status = json.load(response)
            self.assertEqual(status['decision'], 'unknown')
            self.assertTrue(status['preview_stale'])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_reject_invalid_rates(self):
        for value in ('0', 'nan', 'inf', '-1'):
            with self.subTest(value=value), self.assertRaises(SystemExit), patch('sys.stderr', io.StringIO()):
                capture.parse_args(['--output', 'test', '--fps', value])

    def test_defaults_keep_full_sensor_4_3_view(self):
        args = capture.parse_args(['--output', 'test'])
        self.assertEqual((args.width, args.height), (1280, 960))
        self.assertFalse(args.allow_crop)

    def test_rejects_non_4_3_size_unless_crop_allowed(self):
        for size in (('1280', '720'), ('1920', '1080')):
            with self.subTest(size=size), self.assertRaises(SystemExit), patch('sys.stderr', io.StringIO()):
                capture.parse_args(['--output', 'test', '--width', size[0], '--height', size[1]])
        args = capture.parse_args(['--output', 'test', '--width', '1280', '--height', '720', '--allow-crop'])
        self.assertEqual((args.width, args.height), (1280, 720))
        self.assertEqual(capture.parse_args(['--output', 'test', '--width', '1600', '--height', '1200']).height, 1200)

    def test_field_of_view_matches_logged_dry_session_crop(self):
        # ScalerCrop logged by the dry dataset sessions at 1280x960 from the 2028x1520 mode.
        fov = capture.field_of_view({'ScalerCrop': [10, 16, 4052, 3040]},
                                    {'ScalerCropMaximum': (8, 16, 4056, 3040)}, {})
        self.assertEqual(fov['status'], 'full')
        cropped = capture.field_of_view({'ScalerCrop': (10, 396, 4052, 2280)}, {},
                                        {'ScalerCrop': ((0, 0, 64, 64), (8, 16, 4056, 3040), None)})
        self.assertEqual(cropped['status'], 'cropped')
        self.assertAlmostEqual(cropped['height_coverage'], .75)
        self.assertEqual(capture.field_of_view({}, {}, {})['status'], 'unverified')

    def session(self, directory, hoop=False, encoder_error=False, capture_error=False,
                scaler_crop=(10, 16, 4052, 3040), extra=()):
        args = capture.parse_args(['--output', str(Path(directory) / 'session'), '--seconds', '.06',
                                   '--process-fps', '100'] + (['--hoop'] if hoop else []) + list(extra))
        camera = Mock()
        camera.camera_properties = {'Model': 'simulated', 'ScalerCropMaximum': (8, 16, 4056, 3040)}
        camera.camera_controls = {'FrameDurationLimits': (20000, 1000000, 33333)}
        camera.camera_configuration.return_value = {'main': 'simulated'}
        # Simulate a proper planar YUV420 frame from the low-resolution stream.
        yuv = np.full((720, 640), 128, dtype=np.uint8)  # 640x480 lores, planar I420
        request = Mock()
        request.make_array.return_value = yuv
        clock = getattr(time, 'CLOCK_BOOTTIME', time.CLOCK_MONOTONIC)
        request.get_metadata.side_effect = lambda: {'SensorTimestamp': int(time.clock_gettime(clock) * 1e9),
                                                    'ScalerCrop': scaler_crop}
        camera.capture_request.side_effect = RuntimeError('CSI failure') if capture_error else lambda: request
        output = Mock()
        output.ptsoutput = io.StringIO()
        output_factory = Mock(return_value=output)
        if encoder_error:
            camera.start_recording.side_effect = lambda *_: output.error_callback(RuntimeError('disk full'))
        processor = Mock()
        # The processor can change its preview pixels without changing the clean main stream.
        def process(image, *unused):
            image[:] = 255
            observation = Mock()
            observation.decision = 'unknown'
            observation.accepted_target = None
            observation.to_dict.return_value = {'decision': 'unknown'}
            return observation
        processor.process.side_effect = process
        server = Mock()
        server.serve_forever.return_value = None
        modules = {'picamera2': SimpleNamespace(Picamera2=Mock(return_value=camera)),
                   'picamera2.encoders': SimpleNamespace(H264Encoder=Mock()),
                   'picamera2.outputs': SimpleNamespace(PyavOutput=output_factory)}
        with patch.dict(sys.modules, modules), patch.object(capture, 'ThreadingHTTPServer', return_value=server), \
                patch.object(capture.signal, 'signal'), patch.object(capture, 'HoopProcessor', return_value=processor), \
                patch.object(replay, 'overlay', side_effect=lambda image, *a, **kw: image), \
                patch.object(capture.shutil, 'which', return_value='/usr/bin/ffmpeg'), \
                patch.object(capture, 'make_10fps_copy', return_value={'status': 'completed', 'fps': 10}) as convert:
            error = None
            try:
                capture.run(args)
            except RuntimeError as caught:
                error = caught
        if error is None:
            convert.assert_called_once_with(args.output)
            camera.stop_recording.assert_called_once()
        else:
            convert.assert_not_called()
        summary = json.loads((args.output / 'session.json').read_text())
        return summary, camera, request, yuv, output_factory, server, error

    def test_records_clean_main_while_processing_separate_low_resolution_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, camera, request, yuv, factory, server, error = self.session(directory, hoop=True)
            self.assertIsNone(error)
            self.assertGreater(summary['processed_frames'], 0)
            self.assertEqual(summary['status'], 'completed')
            self.assertEqual(summary['requested_capture_fps'], 50)
            config = camera.create_video_configuration.call_args.kwargs
            self.assertEqual(config['main']['size'], (1280, 960))
            self.assertEqual(config['lores']['size'], (640, 480))
            self.assertEqual(config['sensor'], {'output_size': (2028, 1520), 'bit_depth': 10})
            self.assertEqual(summary['field_of_view']['status'], 'full')
            camera.set_controls.assert_called_once_with({'FrameDurationLimits': (20000, 20000)})
            self.assertTrue(np.all(yuv == 128))
            request.release.assert_called()
            camera.stop_recording.assert_called_once()
            camera.close.assert_called_once()
            self.assertTrue(factory.call_args.args[0].endswith('clean.mp4'))
            server.shutdown.assert_called_once()

    def test_encoder_failure_stops_and_marks_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, camera, _, _, _, _, error = self.session(directory, encoder_error=True)
            self.assertIn('disk full', str(error))
            self.assertEqual(summary['status'], 'failed')
            camera.stop_recording.assert_called_once()
            camera.close.assert_called_once()

    def test_camera_failure_still_finalizes_video(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, camera, _, _, _, _, error = self.session(directory, capture_error=True)
            self.assertIn('CSI failure', str(error))
            self.assertEqual(summary['status'], 'failed')
            camera.stop_recording.assert_called_once()
            camera.close.assert_called_once()

    def test_cropped_sensor_stops_run(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, camera, _, _, _, _, error = self.session(directory, scaler_crop=(10, 396, 4052, 2280))
            self.assertIn('cropped the sensor', str(error))
            self.assertEqual(summary['status'], 'failed')
            self.assertEqual(summary['field_of_view']['status'], 'cropped')
            camera.stop_recording.assert_called_once()
            camera.close.assert_called_once()

    def test_allow_crop_records_reduced_view(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, _, _, _, _, _, error = self.session(
                directory, scaler_crop=(10, 396, 4052, 2280),
                extra=['--width', '1280', '--height', '720', '--allow-crop'])
            self.assertIsNone(error)
            self.assertEqual(summary['status'], 'completed')
            self.assertAlmostEqual(summary['field_of_view']['height_coverage'], .75)

    def test_real_tracker_accepts_ring_then_withholds_on_blank(self):
        import cv2
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.ellipse(image, (320, 240), (130, 100), 0, 0, 360, (255, 255, 255), 16)
        processor = capture.HoopProcessor()
        processor.process(image, 0, lambda: .01)
        observation = processor.process(image, .1, lambda: .01)
        self.assertIsNotNone(observation.accepted_target)
        observation = processor.process(np.zeros_like(image), .2, lambda: .01)
        self.assertIsNone(observation.accepted_target)


if __name__ == '__main__':
    unittest.main()
