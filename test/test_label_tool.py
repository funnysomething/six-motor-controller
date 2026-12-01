"""Label geometry, storage, server guards and YOLO export."""

import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from http.server import ThreadingHTTPServer

import cv2
import numpy as np

from raspberry_pi.underwater_vision.hoop import Camera, HoopModel, HoopPose, axis_error_deg, rims
from scripts.vision import label_tool as tool
from scripts.vision.hoop_labels import CLASSES, fill, fit_clicks, frame_objects, hoop_masks, mask_polygon, yolo_lines
from scripts.vision.hoop_synthetic import render

CAMERA = Camera(490, 490, 320, 240, (640, 480))
POSE = HoopPose((.03, -.02, .6), 25., 5.)


def clicks(pose, rng=None, noise=0.):
    curves = [CAMERA.project(p) for p in rims(pose.vector(), HoopModel())]
    rng = rng or np.random.default_rng(0)
    return [(c[::s] + rng.normal(0, noise, c[::s].shape)).tolist() for c, s in zip(curves, (8, 10))]


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


class GeometryTests(unittest.TestCase):
    def test_clicks_recover_pose_for_several_views(self):
        for pose in (POSE, HoopPose((-.1, .03, .5), -50., -8.), HoopPose((0, 0, .8), 4., 2.)):
            with self.subTest(pose=pose):
                fitted, depth, rms = fit_clicks(*clicks(pose, noise=1.), CAMERA)
                self.assertLess(axis_error_deg(fitted, pose), 4)
                self.assertLess(rms, 2)
                truth = hoop_masks(pose, HoopModel().depth, CAMERA)
                for name, mask in hoop_masks(fitted, depth, CAMERA).items():
                    if truth[name].sum() > 1500:
                        self.assertGreater(iou(mask, truth[name]), .85, name)

    def test_too_few_or_nonfinite_clicks_are_refused(self):
        near, far = clicks(POSE)
        for a, b in ((near[:4], far), (near, far[:2]), ([[float('nan'), 1]] * 6, far)):
            with self.assertRaises(ValueError):
                fit_clicks(a, b, CAMERA)

    def test_masks_match_ray_traced_surfaces_and_do_not_overlap(self):
        for pose in (POSE, HoopPose((0, 0, .6), 0., 0.), HoopPose((.05, 0, .6), -55., 6.)):
            image = render(pose, CAMERA, blur=.01, noise=0, cluttered=False, inside=(0, 0, 255), outside=(0, 255, 0), shading=0)
            seen = dict(hoop_inside=image[..., 2] - image[..., 0].astype(int) > 150, hoop_outside=image[..., 1].astype(int) - image[..., 0] > 150)
            masks = hoop_masks(pose, HoopModel().depth, CAMERA)
            for name, mask in seen.items():
                if mask.sum() > 500:
                    self.assertGreater(iou(mask, masks[name]), .9, (pose, name))
            self.assertLessEqual(sum(m.astype(int) for m in masks.values()).max(), 1)

    def test_erase_polygon_is_removed(self):
        block = [[200, 150], [320, 150], [320, 300], [200, 300]]
        for mask in hoop_masks(POSE, .11, CAMERA, [block]).values():
            self.assertFalse((mask & fill(block, mask.shape)).any())

    def test_polygon_round_trip_keeps_holes_and_parts(self):
        ring = np.zeros((480, 640), np.uint8)
        cv2.circle(ring, (300, 240), 150, 1, -1)
        cv2.circle(ring, (300, 240), 110, 0, -1)
        split = ring.copy()
        split[:, 280:320] = 0
        for mask in (ring.astype(bool), split.astype(bool)):
            self.assertGreater(iou(fill(mask_polygon(mask), mask.shape), mask), .93)
        self.assertIsNone(mask_polygon(np.zeros((10, 10), bool)))

    def test_yolo_lines_are_normalized_with_class_index(self):
        label = dict(focal=490, statues=[dict(polygon=[[-50, 10], [100, 10], [100, 90]], reflection=True)], erase=[],
                     hoops=[dict(center=list(POSE.center), yaw=25., elevation=5., depth=.11, reflection=False)])
        objects = frame_objects(label, (640, 480))
        self.assertEqual([o[0] for o in objects], ['testudo', 'hoop_inside', 'hoop_outside', 'hoop_opening'])
        self.assertEqual([o[2] for o in objects], [True, False, False, False])
        for line, (name, _, _) in zip(yolo_lines(objects, (640, 480)), objects):
            values = line.split()
            self.assertEqual(int(values[0]), CLASSES.index(name))
            self.assertEqual(len(values) % 2, 1)
            self.assertGreaterEqual(len(values), 7)
            self.assertTrue(all(0 <= float(v) <= 1 for v in values[1:]))


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def session(self, name, images=2, bootstrap=False):
        frames = self.root / name / 'frames'
        frames.mkdir(parents=True)
        for k in range(images):
            cv2.imwrite(str(frames / f'{name}-{k:06d}.jpg'), render(POSE, CAMERA))
        (self.root / name / 'session.json').write_text(json.dumps(dict(bootstrap=bootstrap)))
        return tool.Session(self.root / name)

    def label(self, session, index, hoop=True, **extra):
        data = dict(index=index, reviewed=True, focal=490, statues=[], erase=[], hoops=[])
        if hoop:
            near, far = clicks(POSE)
            data['hoops'] = [dict(session.fit(dict(index=index, near=near, far=far, focal=490, snap=True)), reflection=False)]
        session.save({**data, **extra})

    def test_select_spreads_and_drops_duplicates(self):
        path = self.root / 'v.avi'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (640, 480))
        for k in range(20):
            writer.write(np.full((480, 640, 3), 40 if k < 10 else 200, np.uint8))
        writer.release()
        chosen = tool.select(path, self.root / 'out', 10)
        self.assertEqual(len(chosen), 2)
        self.assertTrue(chosen[0] < 10 <= chosen[1])
        with self.assertRaises(FileExistsError):
            tool.select(path, self.root / 'out', 10)

    def test_fit_snaps_and_label_survives_reload(self):
        session = self.session('a')
        near, far = clicks(POSE, noise=2.)
        fit = session.fit(dict(index=0, near=near, far=far, focal=490, snap=True))
        self.assertTrue(fit['snapped'])
        self.assertLess(axis_error_deg(HoopPose(tuple(fit['center']), fit['yaw'], fit['elevation']), POSE), 3)
        self.label(session, 0)
        self.assertEqual(len(tool.Session(self.root / 'a').load(0)['hoops']), 1)

    def test_bad_labels_are_refused_and_do_not_replace_saved_one(self):
        session = self.session('a')
        self.label(session, 0)
        before = session.path(0).read_text()
        good = dict(index=0, reviewed=True, focal=490, statues=[], hoops=[], erase=[])
        for bad in (dict(index=9), dict(index='../x'), dict(focal=float('nan')), dict(statues=[dict(polygon=[[0, 0]], reflection=False)]),
                    dict(statues=[dict(polygon=[[0, 0], [9, 0], [9, 9]], reflection=None)]),
                    dict(erase=[[['a', 1], [2, 2], [3, 3]]])):
            with self.assertRaises((ValueError, TypeError)):
                session.save({**good, **bad})
        self.assertEqual(session.path(0).read_text(), before)

    def test_export_keeps_sessions_separate_and_counts_negatives(self):
        train, val = self.session('a', 3), self.session('b', 2)
        self.label(train, 0)
        self.label(train, 1, hoop=False)
        self.label(val, 0)
        self.label(val, 1, skip=True)
        counts = tool.export(self.root / 'out', dict(train=[train.directory], val=[val.directory], test=[]))
        self.assertEqual((counts['train']['images'], counts['train']['negatives'], counts['train']['unreviewed']), (2, 1, 1))
        self.assertEqual((counts['val']['images'], counts['val']['skipped']), (1, 1))
        self.assertEqual((self.root / 'out/labels/train/a-000001.txt').read_text(), '')
        self.assertIn('3: hoop_opening', (self.root / 'out/data.yaml').read_text())
        self.assertNotIn(str(self.root), (self.root / 'out/data.yaml').read_text())

    def test_ignored_area_is_greyed_out_and_not_a_negative(self):
        train, val = self.session('a', 2), self.session('b')
        area = [[200, 100], [440, 100], [440, 400], [200, 400]]
        statue = dict(polygon=[[20, 20], [300, 20], [300, 200], [20, 200]], reflection=False)
        self.label(train, 0, hoop=False, ignore=[area], statues=[statue])
        self.label(train, 1, hoop=False, ignore=[area])
        self.label(val, 0)
        counts = tool.export(self.root / 'out', dict(train=[train.directory], val=[val.directory], test=[]))['train']
        self.assertEqual((counts['images'], counts['negatives'], counts['with_ignored_area'], counts['testudo']), (2, 0, 2, 1))
        image = cv2.imread(str(self.root / 'out/images/train/a-000000.jpg'))
        self.assertLess(np.abs(image[150:350, 220:420].astype(int) - 114).max(), 12)
        self.assertEqual((image[420:, :] == cv2.imread(str(train.directory / 'frames/a-000000.jpg'))[420:, :]).mean() > .5, True)
        values = np.array((self.root / 'out/labels/train/a-000000.txt').read_text().split()[1:], float).reshape(-1, 2) * (640, 480)
        self.assertFalse((fill(values, (480, 640)) & fill(area, (480, 640)))[105:395, 205:435].any())

    def test_labels_from_before_ignore_still_export(self):
        train, val = self.session('a'), self.session('b')
        for session in (train, val):
            self.label(session, 0)
            label = session.load(0)
            del label['ignore']
            session.path(0).write_text(json.dumps(label))
        self.assertEqual(tool.export(self.root / 'out', dict(train=[train.directory], val=[val.directory], test=[]))['train']['hoop_opening'], 1)

    def test_export_refuses_leaks_and_cleans_up(self):
        train, boot = self.session('a'), self.session('b', bootstrap=True)
        self.label(train, 0)
        self.label(boot, 0)
        for splits in (dict(train=[train.directory], val=[train.directory], test=[]), dict(train=[train.directory], val=[], test=[]),
                       dict(train=[train.directory], val=[boot.directory], test=[])):
            with self.assertRaises(ValueError):
                tool.export(self.root / 'out', splits)
        empty = self.session('c')
        with self.assertRaises(ValueError):
            tool.export(self.root / 'out', dict(train=[train.directory], val=[empty.directory], test=[]))
        self.assertFalse((self.root / 'out').exists())

    def test_trial_split_is_fixed_blocks_with_gaps(self):
        split = [tool.trial_split(k, 999) for k in range(1000)]
        self.assertEqual({split[k] for k in range(215, 285)}, {'val'})
        self.assertEqual({split[k] for k in (*range(0, 190), *range(315, 485))}, {'train'})
        train = [k for k in range(1000) if split[k] == 'train']
        val = np.array([k for k in range(1000) if split[k] == 'val'])
        self.assertGreaterEqual(min(np.abs(val - k).min() for k in train), tool.TRIAL_GAP - 1)

    def test_trial_export_is_marked_and_allowed_for_bootstrap_only_via_trial(self):
        boot = self.session('a', 10, bootstrap=True)
        for k in range(10):
            self.label(boot, k, hoop=k % 2 == 0)
        with patch.object(tool, 'TRIAL_GAP', 0):
            self.assertEqual(tool.main(['trial', str(boot.directory), str(self.root / 'out')]), 0)
        self.assertTrue(json.loads((self.root / 'out/summary.json').read_text())['trial_only'])
        self.assertEqual(len(list((self.root / 'out/images/val').iterdir())), 3)

    def test_server_serves_local_requests_only(self):
        session = self.session('a')
        server = ThreadingHTTPServer(('127.0.0.1', 0), lambda *a: None)
        port = server.server_port
        server.RequestHandlerClass = tool.handler(session, Path(tool.__file__).with_name('label_tool.html'), port)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def call(method, path, body=None, **headers):
            connection = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
            connection.request(method, path, body, headers)
            response = connection.getresponse()
            data = response.read()
            connection.close()
            return response.status, data
        try:
            self.assertEqual(call('GET', '/')[0], 200)
            self.assertEqual(json.loads(call('GET', '/api/session')[1])['status'], [None, None])
            self.assertFalse(json.loads(call('GET', '/api/label?i=0')[1])['reviewed'])
            for path in ('/api/frame?i=7', '/api/frame?i=-1', '/api/frame?i=..%2Fx', '/api/frame'):
                self.assertEqual(call('GET', path)[0], 400, path)
            self.assertEqual(call('GET', '/api/session', Host='evil.example')[0], 403)
            self.assertEqual(call('POST', '/api/save', '{}', Origin='http://evil.example')[0], 403)
            self.assertEqual(call('POST', '/api/save', '{bad')[0], 400)
            self.assertEqual(call('POST', '/api/fit', json.dumps(dict(index=0, near=[], far=[])))[0], 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == '__main__':
    unittest.main()
