#!/usr/bin/env python3
"""Copy label frames out of controlsd vision recordings (*-vision.mp4) into label_tool sessions.

The recordings have the live overlays drawn into the pixels: mask tints, statue boxes, hoop rims and two
lines of text. A frame with a tint or box would teach the network the overlay, so:

- with the matching *-vision.jsonl (one line per video frame after a header line), frames whose line lists a
  detection, a statue track or a hoop outline are never picked;
- without it (the 2026-12-08 hoop runs), frames with a drawn box or rim outline are found by colour and
  never picked; mask tints have no box, so mark tinted frames "skip" while labelling;
- the phase text (top) and run clock (bottom left) are painted grey in every copied frame.

A *-vision-raw.mp4 (controlsd --vision-raw) has nothing drawn on it: every frame can be picked as it is, and it
is used instead of the annotated video of the same run.

  log_frames.py LOG_DIR OUT_DIR [--count 40]                one session per recording in LOG_DIR
  log_frames.py VIDEO OUT_DIR --count 120 --focus 28:31 42:46  extra frames in these video-time windows

Each session is OUT_DIR/<recording name without -vision>, ready for `label_tool.py serve`.
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.vision.hoop_labels import IGNORE_GREY  # noqa: E402

# Text drawn by raspberry_pi/imx500_seg.py, in pixels of the 1280x960 recording: the phase at (12, 36),
# scale 1.0, thickness 5, and the clock at (12, height - 16), scale 0.8. Boxes include a margin.
TEXT_BANDS = ((0, 0, None, 52), (0, -54, 470, None))  # x0, y0, x1, y1; negative from the far edge, None = edge


def text_rects(width, height):
    rects = []
    for x0, y0, x1, y1 in TEXT_BANDS:
        x0, x1 = (v if v is None or v >= 0 else width + v for v in (x0, x1))
        y0, y1 = (v if v is None or v >= 0 else height + v for v in (y0, y1))
        rects.append((x0, y0, width if x1 is None else min(x1, width), height if y1 is None else min(y1, height)))
    return rects


def paint_text(image):
    image = image.copy()
    for x0, y0, x1, y1 in text_rects(image.shape[1], image.shape[0]):
        image[y0:y1, x0:x1] = IGNORE_GREY
    return image


# Colours imx500_seg.draw uses for statue boxes (undecided, real, reflection) and hoop rims (candidate, confirmed).
LINE_COLOURS = ((0, 220, 255), (0, 220, 0), (0, 0, 255), (0, 255, 0))


def drawn_lines(image):
    """True when the frame has a long straight run of a box or rim colour: the recorder drew on it."""
    small = cv2.resize(image, (image.shape[1] // 2, image.shape[0] // 2), interpolation=cv2.INTER_NEAREST).astype(np.int16)
    for colour in LINE_COLOURS:
        near = (np.abs(small - np.array(colour, np.int16)).max(2) <= 45).astype(np.uint8)
        for kernel in ((2, 20), (20, 2)):  # 3 px lines at full size, at least 40 px long
            if cv2.morphologyEx(near, cv2.MORPH_OPEN, np.ones(kernel, np.uint8)).any():
                return True
    return False


def overlaid(line):
    """True when the recorder drew a tint, box or hoop outline on this frame."""
    hoop = line.get('hoop') or {}
    return bool(line.get('detections') or line.get('statue_tracks') or hoop.get('center_m'))


def overlay_flags(jsonl, frames):
    """Per video frame: True if overlaid. The log has a header line, then one line per frame."""
    lines = [json.loads(text) for text in jsonl.read_text().splitlines() if text.strip()]
    rows = [line for line in lines if 't' in line]
    if abs(len(rows) - frames) > 2:
        raise ValueError(f'{jsonl.name} has {len(rows)} frame lines for {frames} video frames; not the same run?')
    flags = [overlaid(row) for row in rows[:frames]]
    return flags + [True] * (frames - len(flags))  # unlogged frames at the end: unknown, so excluded


def is_raw(video):
    return Path(video).stem.endswith('-vision-raw')


def scan(video, raw=False):
    """[(sharpness, 64x48 grey thumbnail, drawn lines)] for every frame in order, the frame rate and (width, height)."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f'Cannot open {video}')
    fps = capture.get(cv2.CAP_PROP_FPS) or 15.
    size = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rows = []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        if raw:
            lines = False
        else:
            image = paint_text(image)  # the phase text is yellow too
            lines = drawn_lines(image)
        small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (64, 48), interpolation=cv2.INTER_AREA)
        sharp = cv2.Laplacian(cv2.resize(image, (640, 480)), cv2.CV_64F).var()
        rows.append((sharp, small.astype(np.float32), lines))
    capture.release()
    if not rows:
        raise RuntimeError(f'{video} has no readable frames')
    return rows, fps, size


def spread(candidates, rows, count, chosen):
    """Sharpest frame of each of `count` runs of candidates, skipping near-copies of frames already chosen."""
    if not len(candidates) or count < 1:
        return
    for part in np.array_split(np.asarray(candidates), min(count, len(candidates))):
        best = max(part, key=lambda i: rows[i][0])
        if all(np.abs(rows[best][1] - rows[j][1]).mean() >= 3 for j in chosen if abs(j - best) < 200):
            chosen.add(int(best))


def pick(rows, fps, count, flags, focus=(), focus_count=0):
    usable = [i for i in range(len(rows)) if not flags[i]]
    chosen = set()
    # The windows first, so they get their full share; one spread over all of them together.
    spread([i for i in usable if any(start <= i / fps < end for start, end in focus)], rows, focus_count, chosen)
    spread(usable, rows, count, chosen)
    return sorted(chosen)


def write_session(video, output, chosen, info, raw=False):
    frames = output / 'frames'
    frames.mkdir(parents=True, exist_ok=False)
    capture, wanted, index = cv2.VideoCapture(str(video)), set(chosen), 0
    while wanted:  # sequential decode: seeking is unreliable in these files
        ok, image = capture.read()
        if not ok:
            break
        if index in wanted:
            cv2.imwrite(str(frames / f'{output.name}-{index:06d}.jpg'), image if raw else paint_text(image),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            wanted.discard(index)
        index += 1
    capture.release()
    (output / 'session.json').write_text(json.dumps(info, indent=2) + '\n')


def session_name(video):
    stem = video.stem
    for suffix in ('-vision-raw', '-vision'):
        if stem.endswith(suffix):
            return stem[:-len(suffix)]
    return stem


def extract(video, out_dir, count, focus=(), focus_count=0):
    video, out_dir = Path(video), Path(out_dir)
    output = out_dir / session_name(video)
    if output.exists():
        raise FileExistsError(f'{output} exists; delete it or choose another OUT_DIR')
    raw = is_raw(video)
    rows, fps, size = scan(video, raw)
    jsonl = video.with_name(session_name(video) + '-vision.jsonl')
    logged = jsonl.is_file() and not raw
    flags = overlay_flags(jsonl, len(rows)) if logged else [r[2] for r in rows]
    chosen = pick(rows, fps, count, flags, focus, focus_count)
    info = dict(video=video.name, frames=len(chosen), bootstrap=False, source='controlsd vision recording',
                video_frames=len(rows), video_fps=fps,
                overlay_check='raw video: nothing drawn' if raw else 'jsonl' if logged else
                'drawn lines only: mark frames with mask tints skip',
                overlay_frames=int(sum(flags)),
                painted_text=[] if raw else [list(r) for r in text_rects(*size)],
                focus_s=[list(w) for w in focus])
    write_session(video, output, chosen, info, raw)
    return output, info


def parse_window(text):
    try:
        start, end = (float(v) for v in text.split(':'))
    except ValueError:
        raise argparse.ArgumentTypeError(f'expected START:END in seconds, got {text!r}') from None
    if not 0 <= start < end:
        raise argparse.ArgumentTypeError(f'window {text!r} must have 0 <= START < END')
    return start, end


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', type=Path, help='a *-vision.mp4 or *-vision-raw.mp4, or a folder of them')
    parser.add_argument('out_dir', type=Path, help='folder that receives one session per recording')
    parser.add_argument('--count', type=int, default=40, help='frames spread over each whole recording')
    parser.add_argument('--focus', type=parse_window, nargs='*', default=[], help='video-time windows START:END (s)')
    parser.add_argument('--focus-count', type=int, default=30, help='frames spread over all --focus windows')
    args = parser.parse_args(argv)
    if args.count < 1 or args.focus_count < 0:
        parser.error('--count must be positive and --focus-count not negative')
    if args.source.is_dir():
        raws = {session_name(v) for v in args.source.glob('*-vision-raw.mp4')}
        videos = sorted([*args.source.glob('*-vision-raw.mp4'),
                         *(v for v in args.source.glob('*-vision.mp4') if session_name(v) not in raws)])
    else:
        videos = [args.source]
    if not videos:
        parser.error(f'no *-vision.mp4 in {args.source}')
    if args.focus and len(videos) > 1:
        parser.error('--focus needs a single recording')
    failed = 0
    for video in videos:
        try:
            output, info = extract(video, args.out_dir, args.count, args.focus, args.focus_count)
            print(f"{output}: {info['frames']} frames of {info['video_frames']} ({info['overlay_check']})", flush=True)
        except (RuntimeError, ValueError, OSError) as error:
            print(f'{video.name}: skipped: {error}', file=sys.stderr)
            failed += 1
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
