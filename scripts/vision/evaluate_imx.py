#!/usr/bin/env python3
"""How much accuracy the int8 IMX500 export costs: float model vs quantized model on the same input.

Both see the image the camera would give the network: the frame letterboxed into the export's 4:3
input (640x480). The quantized model runs from model_imx.onnx with Sony's quantizer ops, and its outputs
go through raspberry_pi/underwater_vision/segmentation.decode, the decoder the Pi uses. Run with the IMX
export environment (model-compression-toolkit, edge-mdt-cl, onnxruntime).
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from raspberry_pi.underwater_vision.segmentation import CLASSES, decode  # noqa: E402
from scripts.vision.evaluate_seg import mask_iou, match, rates, read_labels  # noqa: E402


def letterbox(image, size):
    """Fit image into size (w, h) with grey bars; returns the padded image and the content window."""
    w, h = size
    scale = min(w / image.shape[1], h / image.shape[0])
    cw, ch = round(image.shape[1] * scale), round(image.shape[0] * scale)
    x, y = (w - cw) // 2, (h - ch) // 2
    out = np.full((h, w, 3), 114, np.uint8)
    out[y:y + ch, x:x + cw] = cv2.resize(image, (cw, ch), interpolation=cv2.INTER_AREA)
    return out, (x, y, cw, ch)


def unbox(mask, window, shape):
    x, y, cw, ch = window
    return cv2.resize(mask[y:y + ch, x:x + cw].astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path, help='float best.pt')
    parser.add_argument('imx_dir', type=Path, help='export directory with model_imx.onnx')
    parser.add_argument('dataset', type=Path, help='exported split with images/ and labels/')
    parser.add_argument('--split', default='val')
    parser.add_argument('--conf', type=float, default=.4)
    parser.add_argument('--output', type=Path, required=True, help='new .json')
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')
    import mct_quantizers
    import onnxruntime
    from edgemdt_cl.pytorch.nms import nms_ort  # noqa: F401  registers the NMS op
    from ultralytics import YOLO
    options = mct_quantizers.get_ort_session_options()
    options.enable_mem_reuse = False
    session = onnxruntime.InferenceSession(str(args.imx_dir / 'model_imx.onnx'), options, providers=['CPUExecutionProvider'])
    _, _, in_h, in_w = session.get_inputs()[0].shape
    model = YOLO(str(args.weights))
    totals = {k: {c: np.zeros(3, int) for c in CLASSES} for k in ('float', 'int8')}
    agreement = {c: [] for c in CLASSES}
    frames = 0
    for path in sorted((args.dataset / 'images' / args.split).glob('*.jpg')):
        image = cv2.imread(str(path))
        shape = image.shape[:2]
        truth = read_labels(args.dataset / 'labels' / args.split / (path.stem + '.txt'), shape)
        boxed, window = letterbox(image, (in_w, in_h))
        result = model.predict(boxed, conf=args.conf, imgsz=(in_h, in_w), device='cpu', verbose=False, retina_masks=True)[0]
        floats = []
        if result.masks is not None:
            for c, m in zip(result.boxes.cls.tolist(), result.masks.data.cpu().numpy() > .5):
                floats.append((CLASSES[int(c)], unbox(m, window, shape)))
        tensor = cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255
        raw = session.run(None, {session.get_inputs()[0].name: tensor})
        quant = [(d.name, unbox(d.mask, window, shape)) for d in decode(raw, (in_w, in_h), (in_w, in_h), args.conf)]
        for c in CLASSES:
            t = [m for n, m in truth if n == c]
            f, q = [m for n, m in floats if n == c], [m for n, m in quant if n == c]
            totals['float'][c] += match(t, f, mask_iou)
            totals['int8'][c] += match(t, q, mask_iou)
            agreement[c] += [max((mask_iou(a, b) for b in q), default=0.) for a in f]
        frames += 1
    summary = dict(frames=frames, split=args.split, conf=args.conf, input=[in_w, in_h],
                   masks_at_iou_50={k: {c: rates(v[c]) for c in CLASSES} for k, v in totals.items()},
                   int8_vs_float_median_iou={c: round(float(np.median(v)), 3) if v else None for c, v in agreement.items()},
                   note='Frames are 16:9 test clips letterboxed into the 4:3 input; on the Pi the full 4:3 frame fills it.')
    args.output.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
