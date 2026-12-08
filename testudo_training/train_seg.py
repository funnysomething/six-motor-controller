#!/usr/bin/env python3
"""Train the four-class underwater segmentation model (YOLO11n-seg, exportable to IMX500)."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

CLASSES = {0: 'testudo', 1: 'hoop_inside', 2: 'hoop_outside', 3: 'hoop_opening'}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='data.yaml from label_tool.py export or trial')
    parser.add_argument('--weights', type=Path, default=Path(__file__).resolve().parents[1] / 'yolo11n.pt',
                        help='pretrained weights; a detection checkpoint supplies the backbone')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', default='cpu', help='cpu, mps or a CUDA index')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parent / 'runs')
    parser.add_argument('--name', default='underwater_seg')
    parser.add_argument('--mask-maps', type=int, default=32,
                        help='mask prototypes the network outputs; 8 cuts the IMX500 output to a quarter')
    args = parser.parse_args(argv)
    if not 1 <= args.mask_maps <= 32:
        parser.error('--mask-maps must be between 1 and 32')
    if min(args.epochs, args.batch) < 1 or args.workers < 0 or args.imgsz < 32 or args.imgsz % 32:
        parser.error('epochs and batch must be positive, imgsz a positive multiple of 32')
    for path in (args.data, args.weights):
        if not path.is_file():
            parser.error(f'missing file: {path}')
    return args


def model_config(mask_maps, directory):
    """YOLO11n-seg with the given number of mask prototypes; 32 is the stock model."""
    if mask_maps == 32:
        return 'yolo11n-seg.yaml'
    import ultralytics
    stock = Path(ultralytics.__file__).parent / 'cfg/models/11/yolo11-seg.yaml'
    text = stock.read_text()
    head = 'Segment, [nc, 32, 256]'
    if text.count(head) != 1:
        raise RuntimeError(f'Unexpected Segment head in {stock}')
    # The file name must keep 'yolo11n' so Ultralytics picks the n scale.
    out = Path(directory) / f'yolo11n-seg-m{mask_maps}.yaml'
    out.write_text(text.replace(head, f'Segment, [nc, {mask_maps}, 256]'))
    return str(out)


def run(args, YOLO, check_dataset):
    dataset = check_dataset(str(args.data.resolve()), autodownload=False)
    if dataset['names'] != CLASSES:
        raise ValueError(f'Expected classes {CLASSES}')
    summary = args.data.parent / 'summary.json'
    trial = summary.exists() and json.loads(summary.read_text()).get('trial_only', False)
    if trial:
        print('TRIAL DATA: train and val come from one recording. Scores check the pipeline, not accuracy.', flush=True)
    scratch = tempfile.TemporaryDirectory()
    model = YOLO(model_config(args.mask_maps, scratch.name), task='segment').load(str(args.weights.resolve()))
    head = model.model.model[-1]
    if head.nm != args.mask_maps:
        raise RuntimeError(f'Model has {head.nm} mask maps, expected {args.mask_maps}')
    model.train(data=str(args.data.resolve()), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
                workers=args.workers, project=str(args.project.resolve()), name=args.name, exist_ok=False, seed=0,
                # Colour is evidence for the statue, so shift hue little; the hoop needs brightness variety.
                hsv_h=.008, hsv_s=.4, hsv_v=.4, degrees=15, scale=.5, fliplr=.5, plots=False, patience=40)
    best = Path(model.trainer.best)
    if not best.is_file():
        raise RuntimeError('Training did not produce best weights')
    (best.parent.parent / 'provenance.json').write_text(json.dumps(dict(
        data=str(args.data), trial_only=trial, weights=args.weights.name, epochs=args.epochs, imgsz=args.imgsz,
        mask_maps=args.mask_maps), indent=2) + '\n')
    print(f'Trained weights: {best.resolve()}', flush=True)
    return 0


def main(argv=None):
    args = parse_args(argv)
    try:
        from ultralytics import YOLO
        from ultralytics.data.utils import check_det_dataset
        return run(args, YOLO, check_det_dataset)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f'Training failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
