#!/usr/bin/env python3
"""Run the underwater segmentation model on the IMX500 and the reflection rules and hoop solver on the Pi.

The camera runs the network on the whole 4:3 sensor (640x480 input, no crop, no stretch). The Pi decodes
the masks, applies the statue pair rule and tracker, optionally runs the hoop solver, and writes one
JSON line per frame with timings. It never sends motor commands. See testudo_training/IMX500.md.
"""

import argparse
import json
import math
import os
import multiprocessing
from multiprocessing import shared_memory
from pathlib import Path
import signal
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raspberry_pi.underwater_capture import SENSOR_MODE, field_of_view  # noqa: E402
from raspberry_pi.underwater_vision import StatueTracker, blobs_from_masks  # noqa: E402
from raspberry_pi.underwater_vision.hoop import Camera, HoopModel  # noqa: E402
from raspberry_pi.underwater_vision.hoop_tracker import HoopTracker, HoopTrackerConfig  # noqa: E402
from raspberry_pi.underwater_vision.segmentation import CLASSES, decode, largest_hoop  # noqa: E402
from raspberry_pi.underwater_vision.state import vision_state  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path, help='network.rpk made by imx500-package')
    parser.add_argument('--labels', type=Path, help='labels.txt from the export (checked against the classes)')
    parser.add_argument('--log', required=True, type=Path, help='new .jsonl file')
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=960)
    parser.add_argument('--fps', type=float, default=15.)
    parser.add_argument('--seconds', type=float, default=60.)
    parser.add_argument('--conf', type=float, default=.4)
    parser.add_argument('--hoop', action='store_true', help='also run the hoop solver on the Pi CPU')
    parser.add_argument('--hoop-inline', action='store_true',
                        help='run the hoop solver in the camera loop instead of its own process (slower; for comparison)')
    parser.add_argument('--focal', type=float, default=965.,
                        help='pixels at 1280 wide; nominal lens value, not an underwater calibration')
    parser.add_argument('--video', type=Path, help='optional annotated .mp4 (costs Pi CPU)')
    parser.add_argument('--raw-video', type=Path,
                        help='optional .mp4 of the camera image with nothing drawn on it, frame for frame with '
                             '--video and the log: training data for the network (costs more Pi CPU)')
    parser.add_argument('--phase-file', help='text file with controlsd\'s phase, drawn on every video frame')
    parser.add_argument('--publish', help='Unix datagram socket for live statue tracks and hoop poses')
    parser.add_argument('--watch-pid', type=int,
                        help='stop, closing the log and video, once this process has ended (controlsd sets it)')
    args = parser.parse_args(argv)
    if not args.model.is_file():
        parser.error(f'{args.model} not found; package packerOut.zip with imx500-package first')
    if args.log.exists() or (args.video and args.video.exists()):
        parser.error('Refusing to overwrite an existing log or video')
    if args.width * 3 != args.height * 4:
        parser.error('Use a 4:3 frame so the frame and the network input show the same field of view')
    if not (math.isfinite(args.fps) and args.fps > 0 and args.seconds > 0 and 0 < args.conf < 1):
        parser.error('fps and seconds must be positive and conf in (0, 1)')
    if args.labels is not None:
        names = tuple(line.strip() for line in args.labels.read_text().splitlines() if line.strip())
        if names != CLASSES:
            parser.error(f'labels.txt lists {names}, expected {CLASSES}')
    return args


class Pipeline:
    """Everything after the network. Hardware-free so it can be tested and replayed."""

    def __init__(self, frame_size, input_size, conf=.4, hoop=False, focal_1280=965.):
        self.frame_size, self.input_size, self.conf = frame_size, input_size, conf
        self.statues = StatueTracker()
        focal = focal_1280 * frame_size[0] / 1280
        self.camera = Camera(focal, focal, frame_size[0] / 2, frame_size[1] / 2, frame_size)
        self.hoops = HoopTracker(self.camera, HoopModel(), HoopTrackerConfig(max_gap_s=.6)) if hoop else None

    def step(self, outputs, image, t):
        timing = {}
        started = time.perf_counter()
        found = [] if outputs is None else decode(outputs, self.input_size, self.frame_size, self.conf)
        timing['decode_ms'] = (time.perf_counter() - started) * 1e3
        started = time.perf_counter()
        tracked = self.statues.update(blobs_from_masks([d.mask for d in found if d.name == 'testudo'], image), t)
        timing['statue_ms'] = (time.perf_counter() - started) * 1e3
        hoop = None
        if self.hoops is not None:
            started = time.perf_counter()
            regions = hoop_regions(found, image.shape[:2]) if self.hoops.pose is None else None
            hoop = update_hoop(self.hoops, image, t, regions)
            timing['hoop_ms'] = (time.perf_counter() - started) * 1e3
        return found, tracked, hoop, timing


def hoop_regions(found, shape):
    return largest_hoop([(d.name, d.mask, d.score) for d in found], shape)


def update_hoop(tracker, image, t, regions):
    """One HoopTracker step; regions (inside, outside, opening) seed acquisition while no hoop is followed."""
    start = None
    if tracker.pose is None and regions is not None:
        from scripts.vision.hoop_init import start_pose
        start = start_pose(*regions, tracker.camera)
    return tracker.update(image, t, start[0] if start else None)


def _hoop_child(connection, memory_name, frame_size, focal_1280, lock, fresh, stop):
    """Child process: run HoopTracker on the newest frame the camera loop has written."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C stops the camera loop, which then stops this process
    memory = shared_memory.SharedMemory(memory_name)
    w, h = frame_size
    shared_image = np.ndarray((h, w, 3), np.uint8, memory.buf)
    shared_masks = np.ndarray((3, h, w), bool, memory.buf, offset=h * w * 3)
    header = np.ndarray(2, np.float64, memory.buf, offset=h * w * 6)  # frame time, regions present
    focal = focal_1280 * w / 1280
    tracker = HoopTracker(Camera(focal, focal, w / 2, h / 2, frame_size), HoopModel(), HoopTrackerConfig(max_gap_s=.6))
    try:
        while not stop.is_set():
            if not fresh.wait(.2):
                continue
            with lock:  # copy out, so the camera loop can write the next frame while this one is solved
                image = shared_image.copy()
                t, has_regions = float(header[0]), bool(header[1])
                regions = tuple(shared_masks.copy()) if has_regions else None
                fresh.clear()
            started = time.perf_counter()
            state = update_hoop(tracker, image, t, regions)
            connection.send((t, state, tracker.pose is None, (time.perf_counter() - started) * 1e3))
    finally:
        del shared_image, shared_masks, header
        memory.close()


class HoopWorker:
    """Runs the hoop tracker in its own process on the newest frame.

    Inline, a slow hoop acquisition holds back the whole camera loop, so the statue rules run at the hoop's
    rate. Here the camera loop writes every frame into shared memory, replacing any frame the hoop process has
    not started, and the hoop process takes the newest one the moment it finishes the last. So the camera loop
    and statue rules keep the camera's rate, and the hoop sees at least as many frames as it would inline.
    """

    def __init__(self, frame_size, focal_1280=965., context='spawn'):
        # spawn, not fork: a child forked after OpenCV has started its threads can crash (seen as SIGSEGV).
        w, h = frame_size
        self.shape = h, w
        self.memory = shared_memory.SharedMemory(create=True, size=h * w * 6 + 16)  # image, three masks, header
        try:
            self.image = np.ndarray((h, w, 3), np.uint8, self.memory.buf)
            self.masks = np.ndarray((3, h, w), bool, self.memory.buf, offset=h * w * 3)
            ctx = multiprocessing.get_context(context)
            self.lock, self.fresh, self.stop = ctx.Lock(), ctx.Event(), ctx.Event()
            self.header = np.ndarray(2, np.float64, self.memory.buf, offset=h * w * 6)
            self.connection, child = ctx.Pipe(duplex=False)
            self.process = ctx.Process(target=_hoop_child, daemon=True, args=(
                child, self.memory.name, frame_size, focal_1280, self.lock, self.fresh, self.stop))
            self.process.start()
            child.close()
        except BaseException:
            self.image = self.masks = self.header = None
            self.memory.close()
            self.memory.unlink()
            raise
        self.state = self.frame_t = None

    def collect(self, timing, wait=False):
        """Take every result the hoop process has sent since the last call, as [(frame_t, state)], oldest first.

        self.state and self.frame_t keep the newest. wait blocks until at least one result is in.
        """
        got = []
        try:
            while self.connection.poll(None if wait and not got else 0):
                self.frame_t, self.state, _, timing['hoop_ms'] = self.connection.recv()
                got.append((self.frame_t, self.state))
        except EOFError:
            raise RuntimeError('The hoop process stopped; its error is printed above') from None
        return got

    def submit(self, image, found, t, timing):
        """Write this frame for the hoop process, replacing one it has not started. False if it was copying."""
        if not self.process.is_alive():
            raise RuntimeError('The hoop process stopped')
        started = time.perf_counter()
        # Regions are always sent: the hoop process uses them only while it has no hoop, as inline.
        regions = hoop_regions(found, self.shape)
        if not self.lock.acquire(block=False):
            return False  # the hoop process is copying the previous frame; it gets the next one
        try:
            self.image[:] = image
            if regions is not None:
                self.masks[:] = regions
            self.header[:] = t, regions is not None
            self.fresh.set()
        finally:
            self.lock.release()
        timing['hoop_send_ms'] = (time.perf_counter() - started) * 1e3
        return True

    def close(self):
        self.stop.set()
        self.process.join(5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(1)
        self.connection.close()
        del self.image, self.masks, self.header
        self.memory.close()
        self.memory.unlink()


def record(found, tracked, hoop, timing, t, capture_ns, hoop_t=None):
    """One log line. hoop_t: time of the frame the hoop state comes from, when it is not this frame."""
    state = vision_state(tracked, capture_ns, time.monotonic_ns())
    state['testudo']['sources'] = ['imx500_seg'] if tracked else []
    if hoop is not None:
        state['hoop'].update(state=hoop.state, phase=hoop.phase)
        if hoop_t is not None:
            state['hoop']['frame_t'] = round(hoop_t, 4)
        if hoop.fit is not None:
            pose = hoop.fit.pose
            state['hoop'].update(center_m=[float(v) for v in pose.center], axis=[float(v) for v in pose.axis],
                                 axis_valid=bool(hoop.fit.axis_valid))
    state['detections'] = [dict(name=d.name, score=round(d.score, 3), box_px=[round(v, 1) for v in d.box])
                           for d in found]
    state['statue_tracks'] = [dict(id=track.id, label=track.label, box_px=[round(v, 1) for v in blob.box])
                              for blob, track in tracked]
    state['timing_ms'] = {k: round(v, 2) for k, v in timing.items()}
    state['t'] = round(t, 4)
    return state


def draw(image, found, tracked, hoop, camera):
    import cv2
    from raspberry_pi.underwater_vision.hoop import rims
    colors = dict(testudo=(0, 140, 255), hoop_inside=(60, 220, 60), hoop_outside=(220, 60, 220),
                  hoop_opening=(255, 200, 0))
    view = image.copy()
    for d in found:
        view[d.mask] = (.6 * view[d.mask] + .4 * np.array(colors[d.name])).astype(np.uint8)
    for blob, track in tracked:
        color = dict(real=(0, 220, 0), reflection=(0, 0, 255), undecided=(0, 220, 255))[track.label]
        x0, y0, x1, y1 = (int(v) for v in blob.box)
        cv2.rectangle(view, (x0, y0), (x1, y1), color, 3)
        cv2.putText(view, f'{track.label} #{track.id}', (x0, max(y0 - 8, 20)), 0, .8, color, 2)
    if hoop is not None and hoop.fit is not None:
        for points in rims(hoop.fit.pose.vector(), HoopModel()):
            cv2.polylines(view, [np.round(camera.project(points)).astype(np.int32)], True,
                          (0, 255, 0) if hoop.state == 'confirmed' else (0, 220, 255), 3)
    return view


def process_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by another user
    return True


def run(args):
    from picamera2 import Picamera2
    from picamera2.devices import IMX500
    imx500 = IMX500(str(args.model))
    input_size = tuple(int(v) for v in imx500.get_input_size())
    if input_size[0] * 3 != input_size[1] * 4:
        raise RuntimeError(f'Network input {input_size} is not 4:3; export with --imgsz 480 640')
    camera = Picamera2(imx500.camera_num)
    camera.configure(camera.create_preview_configuration(
        main={'size': (args.width, args.height), 'format': 'RGB888'},
        sensor={'output_size': SENSOR_MODE, 'bit_depth': 10},
        controls={'FrameRate': args.fps}, buffer_count=12))
    pipeline = Pipeline((args.width, args.height), input_size, args.conf, args.hoop and args.hoop_inline, args.focal)
    worker = writer = raw_writer = sender = None
    if args.publish:
        from raspberry_pi.stabilization.runtime.vision_link import Sender, frame_message
        sender = Sender(args.publish)
    if args.phase_file:
        from raspberry_pi.stabilization.runtime.vision_link import read_phase
    print('Loading the network into the IMX500; the first load can take minutes.', flush=True)
    imx500.show_network_fw_progress_bar()
    camera.start()
    # The clock starts at the first frame: the firmware upload (about 45 s on first load) happens inside
    # the first capture and must not count against --seconds or the frame rate.
    begin, frames, missing, checked = None, 0, 0, False
    window_start, window_frames = None, 0
    try:
        if args.hoop and not args.hoop_inline:
            worker = HoopWorker((args.width, args.height), args.focal)
        with args.log.open('w', buffering=1) as log:  # line by line: controlsd waits for the first frame
            while begin is None or time.monotonic() - begin < args.seconds:
                waited = time.perf_counter()
                request = camera.capture_request()
                grabbed = time.perf_counter()
                try:
                    metadata = request.get_metadata()  # converts every control, the network output included
                    converted = time.perf_counter()
                    image = request.make_array('main')
                finally:
                    request.release()
                copied = time.perf_counter()
                if begin is None:
                    begin = window_start = time.monotonic()
                    print(f'First frame after {grabbed - waited:.1f} s (firmware upload). Timing starts now.', flush=True)
                if not checked:
                    fov = field_of_view(metadata, camera.camera_properties, camera.camera_controls)
                    print(f"Field of view: {fov['status']} {fov}", flush=True)
                    log.write(json.dumps(dict(field_of_view=fov, input_size=input_size)) + '\n')
                    if fov['status'] == 'cropped':
                        raise RuntimeError('ISP output is cropped; masks would not line up with the frame')
                    checked = True
                parsing = time.perf_counter()
                outputs = imx500.get_outputs(metadata, add_batch=True)
                parsed = time.perf_counter()
                missing += outputs is None  # network result not ready for this frame
                t = time.monotonic() - begin
                found, tracked, hoop, timing = pipeline.step(outputs, image, t)
                hoop_t = None
                if worker is not None:
                    worker.collect(timing)
                    hoop, hoop_t = worker.state, worker.frame_t
                if sender is not None:  # publish before submitting more work or encoding video
                    sender.send(frame_message(begin + t, (args.width, args.height), tracked, outputs is not None,
                                              hoop, None if hoop_t is None else begin + hoop_t))
                if worker is not None:
                    worker.submit(image, found, t, timing)
                if frames:  # the first wait includes the firmware upload
                    timing['wait_ms'] = (grabbed - waited) * 1e3
                timing['meta_ms'] = (converted - grabbed) * 1e3
                timing['copy_ms'] = (copied - converted) * 1e3
                timing['parse_ms'] = (parsed - parsing) * 1e3
                kpi = imx500.get_kpi_info(metadata) if hasattr(imx500, 'get_kpi_info') else None
                if kpi:
                    timing['dnn_ms'], timing['dsp_ms'] = (float(v) for v in kpi)
                started = time.perf_counter()
                if args.raw_video is not None:  # before anything is drawn
                    import cv2
                    if raw_writer is None:
                        raw_writer = cv2.VideoWriter(str(args.raw_video), cv2.VideoWriter_fourcc(*'mp4v'), args.fps,
                                                     (args.width, args.height))
                    raw_writer.write(image)
                    timing['raw_video_ms'] = (time.perf_counter() - started) * 1e3
                    started = time.perf_counter()
                if args.video is not None:
                    import cv2
                    if writer is None:
                        writer = cv2.VideoWriter(str(args.video), cv2.VideoWriter_fourcc(*'mp4v'), args.fps,
                                                 (args.width, args.height))
                    view = draw(image, found, tracked, hoop, pipeline.camera)
                    # Run time on every frame: the video plays at --fps even when the Pi records fewer.
                    cv2.putText(view, f't {begin + t:.2f} s  run {t:6.2f} s', (12, args.height - 16), 0, .8,
                                (255, 255, 255), 2)
                    if args.phase_file:  # controlsd's phase, read every frame: it changes at any step
                        phase = read_phase(args.phase_file)
                        if phase:
                            cv2.putText(view, phase, (12, 36), 0, 1.0, (0, 0, 0), 5)
                            cv2.putText(view, phase, (12, 36), 0, 1.0, (0, 255, 255), 2)
                    writer.write(view)
                    timing['video_ms'] = (time.perf_counter() - started) * 1e3
                state = record(found, tracked, hoop, timing, t, metadata.get('SensorTimestamp', 0), hoop_t)
                state['network_output'] = outputs is not None
                state['t_mono'] = round(begin + t, 4)  # time.monotonic(), the clock of controlsd's "t"
                log.write(json.dumps(state) + '\n')
                frames += 1
                window_frames += 1
                now = time.monotonic()
                if now - window_start >= 1:
                    shown = {k: round(v, 1) for k, v in timing.items()}
                    print(f"{window_frames / (now - window_start):5.1f} FPS | statue {state['testudo']['state']} "
                          f"({len(tracked)} seen) | hoop {state['hoop']['state']} | detections {len(found)} | "
                          f"no network output {missing} | ms {shown}", flush=True)
                    window_start, window_frames = now, 0
                if args.watch_pid is not None and not process_alive(args.watch_pid):
                    print(f'Process {args.watch_pid} has ended; stopping.', flush=True)
                    break
    finally:
        camera.stop()
        if worker is not None:
            worker.close()
        for video in (writer, raw_writer):
            if video is not None:
                video.release()
        if sender is not None:
            sender.close()
    elapsed = time.monotonic() - begin if begin is not None else 0.
    print(f'{frames} frames in {elapsed:.1f} s after the first frame ({frames / max(elapsed, 1e-9):.1f} FPS), '
          f'{missing} without network output. Log: {args.log}')
    return 0


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    args = parse_args(argv)
    for name in ('SIGTERM', 'SIGHUP'):
        signal.signal(getattr(signal, name), interrupted)
    try:
        return run(args)
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
