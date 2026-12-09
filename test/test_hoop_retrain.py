"""Hoop retraining data path: frames from recordings, hazy copies, hand-drawn regions and the Testudo gate."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scripts.vision import augment_haze, label_tool, log_frames, seg_gate
from scripts.vision.hoop_labels import IGNORE_GREY, frame_objects
from testudo_training import export_imx500, train_seg

SIZE = (320, 240)


def write_video(path, frames, fps=15):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), fps, SIZE)
    for frame in frames:
        writer.write(frame)
    writer.release()


def scene(k):
    """A distinct, textured frame per k."""
    rng = np.random.default_rng(k)
    image = cv2.resize(rng.integers(0, 255, (24, 32, 3), np.uint8), SIZE, interpolation=cv2.INTER_NEAREST)
    return cv2.GaussianBlur(image, (0, 0), 1)


class LogFramesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_frames_with_a_logged_overlay_are_never_picked(self):
        video = self.root / 'statue-1-vision.avi'
        write_video(video, [scene(k) for k in range(30)])
        lines = [dict(field_of_view={}, input_size=[640, 480])]
        for k in range(30):
            lines.append(dict(t=k / 15, detections=[dict(name='testudo')] if k % 2 else [], statue_tracks=[], hoop={}))
        video.with_suffix('.jsonl').write_text('\n'.join(json.dumps(line) for line in lines) + '\n')
        output, info = log_frames.extract(video, self.root / 'out', count=30)
        picked = sorted(int(p.stem.rsplit('-', 1)[1]) for p in (output / 'frames').glob('*.jpg'))
        self.assertTrue(picked)
        self.assertTrue(all(k % 2 == 0 for k in picked))
        self.assertEqual((output.name, info['overlay_check'], info['overlay_frames']), ('statue-1', 'jsonl', 15))

    def test_a_log_for_another_run_is_refused(self):
        video = self.root / 'a-vision.avi'
        write_video(video, [scene(k) for k in range(30)])
        video.with_suffix('.jsonl').write_text(json.dumps(dict(input_size=[640, 480])) + '\n' + json.dumps(dict(t=0)) + '\n')
        with self.assertRaises(ValueError):
            log_frames.extract(video, self.root / 'out', count=5)

    def test_drawn_boxes_are_found_without_a_log_and_text_is_painted(self):
        frames = [scene(k) for k in range(20)]
        for k in range(0, 20, 2):
            cv2.rectangle(frames[k], (60, 60), (200, 180), (0, 220, 255), 3)  # an "undecided" statue box
        video = self.root / 'hoop-1-vision.avi'
        write_video(video, frames)
        self.assertTrue(log_frames.drawn_lines(frames[0]))
        self.assertFalse(log_frames.drawn_lines(frames[1]))
        output, info = log_frames.extract(video, self.root / 'out', count=20)
        picked = [int(p.stem.rsplit('-', 1)[1]) for p in (output / 'frames').glob('*.jpg')]
        self.assertTrue(picked and all(k % 2 for k in picked))
        image = cv2.imread(str(next((output / 'frames').glob('*.jpg'))))
        self.assertLess(np.abs(image[:40].astype(int) - IGNORE_GREY).max(), 12)
        self.assertEqual(info['overlay_frames'], 10)

    def test_focus_windows_get_extra_frames(self):
        video = self.root / 'hoop-2-vision.avi'
        write_video(video, [scene(k) for k in range(150)], fps=15)
        rows, fps, _ = log_frames.scan(video)
        flags = [False] * len(rows)
        plain = log_frames.pick(rows, fps, 5, flags)
        focused = log_frames.pick(rows, fps, 5, flags, focus=[(4., 6.)], focus_count=10)
        inside = lambda picked: sum(60 <= k < 90 for k in picked)
        self.assertGreaterEqual(inside(focused), 10)
        self.assertLess(inside(plain), 3)

    def test_raw_video_replaces_the_annotated_one_and_is_not_painted(self):
        write_video(self.root / 'run-vision.avi', [scene(k) for k in range(10)])
        raw = self.root / 'run-vision-raw.avi'
        write_video(raw, [scene(k) for k in range(10)])
        self.assertEqual(log_frames.session_name(raw), 'run')
        output, info = log_frames.extract(raw, self.root / 'out', count=3)
        self.assertEqual(info['painted_text'], [])
        image = cv2.imread(str(next((output / 'frames').glob('*.jpg'))))
        self.assertGreater(np.abs(image[:40].astype(int) - IGNORE_GREY).max(), 40)


class HazeTests(unittest.TestCase):
    def test_copies_keep_labels_and_only_touch_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ('train', 'val'):
                (root / 'images' / split).mkdir(parents=True)
                (root / 'labels' / split).mkdir(parents=True)
                cv2.imwrite(str(root / 'images' / split / 'a.jpg'), scene(1))
                (root / 'labels' / split / 'a.txt').write_text('1 0.1 0.1 0.5 0.1 0.5 0.5\n')
            (root / 'summary.json').write_text('{}')
            self.assertEqual(augment_haze.augment(root, copies=2), 2)
            self.assertEqual(sorted(p.name for p in (root / 'images/train').glob('*.jpg')), ['a-haze0.jpg', 'a-haze1.jpg', 'a.jpg'])
            self.assertEqual((root / 'labels/train/a-haze1.txt').read_text(), '1 0.1 0.1 0.5 0.1 0.5 0.5\n')
            self.assertEqual(len(list((root / 'images/val').glob('*.jpg'))), 1)
            hazy = cv2.imread(str(root / 'images/train/a-haze0.jpg')).astype(float)
            self.assertLess(hazy.std(), scene(1).astype(float).std())  # lower contrast
            self.assertEqual(json.loads((root / 'summary.json').read_text())['haze']['images_added'], 2)
            with self.assertRaises(ValueError):
                augment_haze.augment(root)


class RegionLabelTests(unittest.TestCase):
    def test_hand_drawn_regions_export_as_hoop_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / 's'
            (session / 'frames').mkdir(parents=True)
            cv2.imwrite(str(session / 'frames/s-000000.jpg'), scene(0))
            tool = label_tool.Session(session)
            band = [[10, 10], [150, 10], [150, 200], [10, 200]]
            tool.save(dict(index=0, reviewed=True, focal=245, statues=[], hoops=[], erase=[], ignore=[],
                           regions=[dict(name='hoop_inside', polygon=band, reflection=False)]))
            label = tool.load(0)
            self.assertEqual(label['regions'][0]['name'], 'hoop_inside')
            names = [name for name, _, _ in frame_objects(label, SIZE)]
            self.assertEqual(names, ['hoop_inside'])
            for bad in (dict(name='testudo', polygon=band, reflection=False), dict(name='hoop_opening', polygon=band, reflection=None)):
                with self.assertRaises(ValueError):
                    tool.save(dict(index=0, reviewed=True, focal=245, statues=[], hoops=[], erase=[], regions=[bad]))


def summary(testudo=(38, 1, 2, .97), hoop=(10, 10, 1), statue_in_empty=0, split='val'):
    found, missed, false, iou = testudo
    rates = lambda f, m, x, i=None: dict(found=f, missed=m, false=x, recall=f / max(f + m, 1), median_iou=i)
    return dict(split=split, masks_at_iou_50=dict(testudo=rates(found, missed, false, iou), hoop_inside=rates(*hoop),
                                                  hoop_outside=rates(*hoop), hoop_opening=rates(*hoop)),
                empty_scenes=dict(model_frames_with_statue=statue_in_empty))


class GateTests(unittest.TestCase):
    def test_testudo_losses_fail_and_hoop_gains_pass(self):
        old = summary()
        self.assertEqual(seg_gate.problems(old, summary(hoop=(18, 2, 1))), [])
        self.assertEqual(seg_gate.problems(old, summary(testudo=(37, 2, 3, .96))), [])  # within one frame
        self.assertTrue(seg_gate.problems(old, summary(testudo=(36, 3, 2, .97))))
        self.assertTrue(seg_gate.problems(old, summary(testudo=(38, 1, 4, .97))))
        self.assertTrue(seg_gate.problems(old, summary(testudo=(38, 1, 2, .90))))
        self.assertTrue(seg_gate.problems(old, summary(statue_in_empty=2)))
        self.assertTrue(seg_gate.problems(old, summary(split='test')))
        self.assertTrue(seg_gate.problems(old, summary(testudo=(30, 1, 2, .97))))  # another dataset


class TrainArgsTests(unittest.TestCase):
    def test_fine_tune_options_are_checked(self):
        with tempfile.NamedTemporaryFile(suffix='.yaml') as data, tempfile.NamedTemporaryFile(suffix='.pt') as weights:
            args = train_seg.parse_args(['--data', data.name, '--weights', weights.name, '--freeze', '10', '--lr0', '.0005'])
            self.assertEqual((args.freeze, args.lr0), (10, .0005))
            for bad in (['--freeze', '23'], ['--lr0', '0']):
                with self.assertRaises(SystemExit):
                    train_seg.parse_args(['--data', data.name, '--weights', weights.name, *bad])


class TwoStepExportTest(unittest.TestCase):
    """The converter runs after the quantizer process has exited, so their memory never adds up."""

    def test_converter_call_is_recorded_not_run(self):
        with tempfile.TemporaryDirectory() as directory:
            command_file = Path(directory) / 'converter.json'
            original = subprocess.run
            try:
                export_imx500.defer_converter(command_file)
                result = subprocess.run(['/venv/bin/imxconv-pt', '-i', 'm.onnx', '-o', 'out/'], check=True)
                self.assertEqual(result.returncode, 0)
                self.assertEqual(json.loads(command_file.read_text()), ['/venv/bin/imxconv-pt', '-i', 'm.onnx', '-o', 'out/'])
                self.assertEqual(subprocess.run(['true']).returncode, 0)  # other commands still run
            finally:
                subprocess.run = original

    def test_parent_runs_converter_after_quantizer_child(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights, data, out = root / 'best.pt', root / 'data.yaml', root / 'best_imx_model'
            weights.touch()
            data.touch()
            calls = []

            def fake_run(command, *rest, **options):
                calls.append(command)
                if '--converter-command-file' in command:  # the quantizer child
                    out.mkdir()
                    (out / 'labels.txt').write_text('testudo\n')
                    Path(command[command.index('--converter-command-file') + 1]).write_text(
                        json.dumps(['imxconv-pt', '-i', str(out / 'model_imx.onnx'), '-o', str(out)]))
                else:  # the converter
                    (out / 'packerOut.zip').touch()
                return subprocess.CompletedProcess(command, 0)

            with patch.object(export_imx500.platform, 'system', return_value='Linux'), \
                    patch.object(export_imx500.subprocess, 'run', side_effect=fake_run):
                code = export_imx500.main(['--weights', str(weights), '--data', str(data)])
            self.assertEqual(code, 0)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[1][0], 'imxconv-pt')

    def test_parent_fails_when_converter_output_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights, data = root / 'best.pt', root / 'data.yaml'
            weights.touch()
            data.touch()

            def fake_run(command, *rest, **options):
                if '--converter-command-file' in command:
                    Path(command[command.index('--converter-command-file') + 1]).write_text(
                        json.dumps(['imxconv-pt', '-o', str(root)]))
                return subprocess.CompletedProcess(command, 0)

            with patch.object(export_imx500.platform, 'system', return_value='Linux'), \
                    patch.object(export_imx500.subprocess, 'run', side_effect=fake_run), \
                    patch('sys.stderr'):
                self.assertEqual(export_imx500.main(['--weights', str(weights), '--data', str(data)]), 1)


if __name__ == '__main__':
    unittest.main()
