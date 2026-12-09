#!/usr/bin/env python3
"""Label underwater frames: pick frames, label them in a browser, export YOLO segmentation data.

  select VIDEO SESSION_DIR   copy spread-out, distinct, sharper frames
  serve  SESSION_DIR         label at http://127.0.0.1:8090
  export OUT --train A B --val C [--test D]   whole sessions per split
  trial  SESSION_DIR OUT     time-block split of ONE session: pipeline check only, not accuracy
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import shutil
import sys
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from raspberry_pi.underwater_vision import classify_pairs, detect_statues  # noqa: E402
from raspberry_pi.underwater_vision.hoop import Camera, HoopModel, HoopPose, rims  # noqa: E402
from raspberry_pi.underwater_vision.statue import StatueConfig, red_mask  # noqa: E402
from scripts.vision.hoop_labels import (CLASSES, fit_clicks, frame_objects, mask_polygon, paint_ignored,  # noqa: E402
                                        snap, yolo_lines)

DEFAULT_FOCAL = 980.  # at 1280 px width


def select(video, output, count, bootstrap=False):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f'Cannot open {video}')
    rows, index = [], 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (64, 48), interpolation=cv2.INTER_AREA)
        sharp = cv2.Laplacian(cv2.resize(image, (640, 360)), cv2.CV_64F).var()
        rows.append((index, sharp, small.astype(np.float32)))
        index += 1
    if not rows:
        raise RuntimeError('Video has no readable frames')
    chosen, previous = [], None
    for part in np.array_split(np.arange(len(rows)), min(count, len(rows))):
        best = max((rows[i] for i in part), key=lambda r: r[1])
        if previous is None or np.abs(best[2] - previous).mean() >= 3:  # skip near-duplicates
            chosen.append(best[0])
            previous = best[2]
    frames = output / 'frames'
    frames.mkdir(parents=True, exist_ok=False)
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    wanted, index = set(chosen), 0
    while True:  # sequential decode: seeking is unreliable in H.264
        ok, image = capture.read()
        if not ok:
            break
        if index in wanted:
            cv2.imwrite(str(frames / f'{output.name}-{index:06d}.jpg'), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        index += 1
    (output / 'session.json').write_text(json.dumps(dict(video=Path(video).name, frames=len(chosen), bootstrap=bootstrap), indent=2) + '\n')
    return chosen


class Session:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.names = sorted(p.name for p in (self.directory / 'frames').glob('*.jpg'))
        if not self.names:
            raise RuntimeError(f'No frames in {directory}/frames; run select first')
        (self.directory / 'labels').mkdir(exist_ok=True)

    def image(self, index):
        return cv2.imread(str(self.directory / 'frames' / self.names[index]))

    def path(self, index):
        return self.directory / 'labels' / (Path(self.names[index]).stem + '.json')

    def load(self, index):
        return json.loads(self.path(index).read_text()) if self.path(index).exists() else None

    def propose(self, index):
        """Unreviewed red statue outlines."""
        image = self.image(index)
        # Looser than detection so the outline keeps the statue's shaded sides.
        mask, _ = red_mask(image, StatueConfig(saturation_min=110, value_min=35))
        blobs = detect_statues(image)
        statues = []
        for blob, kind in zip(blobs, classify_pairs(blobs)):
            x0, y0, x1, y1 = (int(round(v)) for v in blob.box)
            px, py = (x1 - x0) // 5, (y1 - y0) // 5
            x0, y0, x1, y1 = max(x0 - px, 0), max(y0 - py, 0), x1 + px, y1 + py
            part = np.zeros_like(mask, bool)
            part[y0:y1, x0:x1] = mask[y0:y1, x0:x1] > 0
            count, ids, stats, _ = cv2.connectedComponentsWithStats(part.astype(np.uint8))
            part = ids == 1 + stats[1:, cv2.CC_STAT_AREA].argmax() if count > 1 else part
            contours, _ = cv2.findContours(part.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            part = cv2.drawContours(np.zeros_like(mask), contours, -1, 1, -1) > 0  # no holes
            polygon = mask_polygon(part, 200)
            if polygon is not None:
                outline = cv2.approxPolyDP(polygon.astype(np.int32)[:, None], 2, True)[:, 0]
                if len(outline) >= 3:
                    statues.append(dict(polygon=outline.tolist(), reflection=dict(real=False, reflection=True).get(kind)))
        return dict(statues=statues, hoops=[], erase=[], ignore=[], regions=[], focal=DEFAULT_FOCAL * image.shape[1] / 1280,
                    reviewed=False)

    def fit(self, data):
        index = self.index(data['index'])
        image = self.image(index)
        h, w = image.shape[:2]
        focal = number(data.get('focal', DEFAULT_FOCAL * w / 1280), 100, 10000)
        camera = Camera(focal, focal, w / 2, h / 2, (w, h))
        near, far = polygon(data['near'], 0), polygon(data['far'], 0)
        pose, depth, rms = fit_clicks(near, far, camera)
        snapped = snap(image, pose, depth, camera) if data.get('snap') else None
        pose = snapped or pose
        curves = [camera.project(p).round(1).tolist() for p in rims(pose.vector(), HoopModel(depth=depth))]
        return dict(center=list(pose.center), yaw=pose.yaw, elevation=pose.elevation, depth=depth, rms_px=rms,
                    snapped=snapped is not None, near=near, far=far, curves=curves)

    def index(self, value):
        if type(value) is not int or not 0 <= value < len(self.names):
            raise ValueError('Bad frame index')
        return value

    def save(self, data):
        index = self.index(data['index'])
        label = dict(reviewed=bool(data['reviewed']), skip=bool(data.get('skip', False)), focal=number(data['focal'], 100, 10000),
                     statues=[dict(polygon=polygon(s['polygon'], 3), reflection=decided(s['reflection'])) for s in data['statues']],
                     hoops=[dict(center=[number(v, -5, 5) for v in h['center']], yaw=number(h['yaw'], -90, 90),
                                 elevation=number(h['elevation'], -90, 90), depth=number(h['depth'], .02, .3),
                                 reflection=decided(h['reflection']), near=polygon(h['near'], 0), far=polygon(h['far'], 0))
                            for h in data['hoops']],
                     erase=[polygon(p, 3) for p in data['erase']],
                     ignore=[polygon(p, 3) for p in data.get('ignore', [])],
                     # Hand-drawn hoop regions, for hoops too close to fit a cylinder to both rims.
                     regions=[dict(name=region_name(r['name']), polygon=polygon(r['polygon'], 3), reflection=decided(r['reflection']))
                              for r in data.get('regions', [])])
        if any(len(h['center']) != 3 for h in label['hoops']):
            raise ValueError('Bad hoop center')
        path = self.path(index)
        partial = path.with_suffix('.partial')
        partial.write_text(json.dumps(label))
        partial.replace(path)
        return dict(ok=True)

    def status(self):
        return [None if (label := self.load(i)) is None else dict(reviewed=label['reviewed'], skip=label['skip'])
                for i in range(len(self.names))]


def number(value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError('Number out of range')
    return float(value)


def region_name(value):
    if value not in CLASSES[1:]:
        raise ValueError('Bad hoop region')
    return value


def decided(value):
    if type(value) is not bool:
        raise ValueError('Mark every statue and hoop as real or reflection first')
    return value


def polygon(points, minimum):
    if not isinstance(points, list) or not minimum <= len(points) <= 5000:
        raise ValueError('Bad polygon')
    return [[number(x, -20000, 20000), number(y, -20000, 20000)] for x, y in points]


def handler(session, page, port):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, kind='application/json', status=200):
            body = json.dumps(body).encode() if kind == 'application/json' else body
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            # Other web pages must not be able to drive this server.
            hosts = (f'127.0.0.1:{port}', f'localhost:{port}')
            origin = self.headers.get('Origin')
            return self.headers.get('Host') in hosts and (origin is None or urlparse(origin).netloc in hosts)

        def run(self, action):
            if not self.local():
                return self.reply(dict(error='local only'), status=403)
            try:
                action()
            except (ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as error:
                self.reply(dict(error=str(error) or type(error).__name__), status=400)

        def do_GET(self):
            url = urlparse(self.path)
            index = lambda: session.index(int(parse_qs(url.query)['i'][0]))

            def action():
                if url.path == '/':
                    self.reply(page.read_bytes(), 'text/html; charset=utf-8')
                elif url.path == '/api/session':
                    self.reply(dict(name=session.directory.name, names=session.names, status=session.status()))
                elif url.path == '/api/frame':
                    self.reply((session.directory / 'frames' / session.names[index()]).read_bytes(), 'image/jpeg')
                elif url.path == '/api/label':
                    i = index()
                    label = session.load(i) or session.propose(i)
                    label.setdefault('ignore', [])  # labels saved by earlier versions
                    label.setdefault('regions', [])
                    h, w = session.image(i).shape[:2]
                    camera = Camera(label['focal'], label['focal'], w / 2, h / 2, (w, h))
                    for hoop in label['hoops']:
                        pose = HoopPose(tuple(hoop['center']), hoop['yaw'], hoop['elevation'])
                        hoop['curves'] = [camera.project(p).round(1).tolist() for p in rims(pose.vector(), HoopModel(depth=hoop['depth']))]
                    self.reply(label)
                else:
                    self.reply(dict(error='not found'), status=404)
            self.run(action)

        def do_POST(self):
            def action():
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 2_000_000:
                    raise ValueError('Bad request size')
                data = json.loads(self.rfile.read(length))
                routes = {'/api/fit': session.fit, '/api/save': session.save}
                if self.path not in routes:
                    return self.reply(dict(error='not found'), status=404)
                self.reply(routes[self.path](data))
            self.run(action)

        def log_message(self, *_):
            pass
    return Handler


TRIAL_BLOCKS, TRIAL_VAL, TRIAL_GAP = 10, (2, 5, 8), 20


def trial_split(number, last):
    """'train', 'val' or None (inside a gap) for a frame number. Fixed, so it cannot be tuned to results."""
    size = (last + 1) / TRIAL_BLOCKS
    block = min(int(number / size), TRIAL_BLOCKS - 1)
    for edge in range(1, TRIAL_BLOCKS):
        differs = (edge - 1 in TRIAL_VAL) != (edge in TRIAL_VAL)
        if differs and abs(number - edge * size) < TRIAL_GAP / 2:
            return None
    return 'val' if block in TRIAL_VAL else 'train'


def export(output, splits, pick=None):
    used = [Path(s).resolve() for sessions in splits.values() for s in sessions]
    if pick is None and len(set(used)) != len(used):
        raise ValueError('A session may appear in only one split')
    if not splits['train'] or not splits['val']:
        raise ValueError('Need at least one train and one val session')
    for split in ('val', 'test') if pick is None else ():
        for directory in splits[split]:
            info = Path(directory) / 'session.json'
            if info.exists() and json.loads(info.read_text()).get('bootstrap'):
                raise ValueError(f'{directory} is bootstrap data and may only be used for training')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    counts, reflections = {}, {}
    try:
        for split, sessions in splits.items():
            if not sessions:
                continue
            (output / 'images' / split).mkdir(parents=True)
            (output / 'labels' / split).mkdir(parents=True)
            counts[split] = dict(images=0, negatives=0, with_ignored_area=0, unreviewed=0, skipped=0, **{c: 0 for c in CLASSES})
            for directory in sessions:
                session = Session(directory)
                for i, name in enumerate(session.names):
                    if pick is not None and pick(name) != split:
                        continue
                    label = session.load(i)
                    if label is None or not label['reviewed']:
                        counts[split]['unreviewed'] += 1
                        continue
                    if label['skip']:
                        counts[split]['skipped'] += 1
                        continue
                    target = output / 'images' / split / name
                    if target.exists():
                        raise ValueError(f'Duplicate frame name {name}; rename one session folder')
                    image = session.image(i)
                    size = image.shape[1], image.shape[0]
                    objects = frame_objects(label, size)
                    if label.get('ignore'):
                        cv2.imwrite(str(target), paint_ignored(image, label), [cv2.IMWRITE_JPEG_QUALITY, 95])
                    else:
                        shutil.copy2(session.directory / 'frames' / name, target)
                    (output / 'labels' / split / (Path(name).stem + '.txt')).write_text('\n'.join(yolo_lines(objects, size)) + ('\n' if objects else ''))
                    reflections[f'{split}/{name}'] = [r for _, _, r in objects]
                    counts[split]['images'] += 1
                    # A greyed-out hoop is not evidence of an empty scene.
                    counts[split]['negatives'] += not objects and not label.get('ignore')
                    counts[split]['with_ignored_area'] += bool(label.get('ignore'))
                    for c, _, _ in objects:
                        counts[split][c] += 1
            if not counts[split]['images']:
                raise ValueError(f'No reviewed frames for {split}')
        yaml = [f'{s}: images/{s}' for s in splits if splits[s]] + ['names:'] + [f'  {i}: {c}' for i, c in enumerate(CLASSES)]
        (output / 'data.yaml').write_text('\n'.join(yaml) + '\n')
        (output / 'reflections.json').write_text(json.dumps(reflections, indent=1) + '\n')
        (output / 'summary.json').write_text(json.dumps(dict(trial_only=pick is not None, counts=counts, sessions={k: [str(s) for s in v] for k, v in splits.items()}), indent=2) + '\n')
    except BaseException:
        shutil.rmtree(output)  # created above by this call
        raise
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('select')
    p.add_argument('video', type=Path)
    p.add_argument('session', type=Path)
    p.add_argument('--count', type=int, default=200)
    p.add_argument('--bootstrap', action='store_true', help='old optics: usable for training only')
    p = commands.add_parser('serve')
    p.add_argument('session', type=Path)
    p.add_argument('--port', type=int, default=8090)
    p = commands.add_parser('export')
    p.add_argument('output', type=Path)
    for split in ('train', 'val', 'test'):
        p.add_argument(f'--{split}', nargs='+', type=Path, default=[])
    p = commands.add_parser('trial')
    p.add_argument('session', type=Path)
    p.add_argument('output', type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == 'select':
            print(f'{len(select(args.video, args.session, args.count, args.bootstrap))} frames in {args.session}')
        elif args.command == 'serve':
            page = Path(__file__).with_name('label_tool.html')
            server = ThreadingHTTPServer(('127.0.0.1', args.port), handler(Session(args.session), page, args.port))
            print(f'Label at http://127.0.0.1:{args.port} (Ctrl-C stops; labels save as you go)', flush=True)
            server.serve_forever()
        elif args.command == 'trial':
            number = lambda name: int(Path(name).stem.rsplit('-', 1)[1])
            last = max(number(n) for n in Session(args.session).names)
            counts = export(args.output, dict(train=[args.session], val=[args.session], test=[]), lambda n: trial_split(number(n), last))
            print(json.dumps(counts, indent=2))
        else:
            print(json.dumps(export(args.output, dict(train=args.train, val=args.val, test=args.test)), indent=2))
    except KeyboardInterrupt:
        pass
    except (RuntimeError, ValueError, OSError) as error:
        print(f'Failed: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
