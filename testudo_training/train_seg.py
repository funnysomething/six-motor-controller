#!/usr/bin/env python3
"""Train the four-class underwater segmentation model (YOLO11n-seg, exportable to IMX500)."""

import argparse
import json
from pathlib import Path
import sys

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
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch) < 1 or args.workers < 0 or args.imgsz < 32 or args.imgsz % 32:
        parser.error('epochs and batch must be positive, imgsz a positive multiple of 32')
    for path in (args.data, args.weights):
        if not path.is_file():
            parser.error(f'missing file: {path}')
    return args


def run(args, YOLO, check_dataset):
    dataset = check_dataset(str(args.data.resolve()), autodownload=False)
    if dataset['names'] != CLASSES:
        raise ValueError(f'Expected classes {CLASSES}')
    summary = args.data.parent / 'summary.json'
    trial = summary.exists() and json.loads(summary.read_text()).get('trial_only', False)
    if trial:
        print('TRIAL DATA: train and val come from one recording. Scores check the pipeline, not accuracy.', flush=True)
    model = YOLO('yolo11n-seg.yaml', task='segment').load(str(args.weights.resolve()))
    model.train(data=str(args.data.resolve()), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
                workers=args.workers, project=str(args.project.resolve()), name=args.name, exist_ok=False, seed=0,
                # Colour is evidence for the statue, so shift hue little; the hoop needs brightness variety.
                hsv_h=.008, hsv_s=.4, hsv_v=.4, degrees=15, scale=.5, fliplr=.5, plots=False, patience=40)
    best = Path(model.trainer.best)
    if not best.is_file():
        raise RuntimeError('Training did not produce best weights')
    (best.parent.parent / 'provenance.json').write_text(json.dumps(dict(
        data=str(args.data), trial_only=trial, weights=args.weights.name, epochs=args.epochs, imgsz=args.imgsz), indent=2) + '\n')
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
