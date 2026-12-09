#!/usr/bin/env python3
"""Add blurred, hazy copies of the training images to an exported dataset (label_tool.py export).

The IMX500 frames from 2026-12-08 are out of focus and washed out by haze in the dome; the frames the model
first learned from are sharp. Each copy gets a Gaussian blur, a veil toward the frame's own mean colour (lower
contrast, the colour cast of the water kept), and JPEG compression. The geometry does not change, so the label
file is copied as it is. Only the train split is touched: val and test stay real frames.

  augment_haze.py DATASET [--copies 1] [--seed 0]
"""

import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

SUFFIX = '-haze'


def hazy(image, rng):
    sigma = rng.uniform(1.5, 4.)
    out = cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigma)
    veil = out.reshape(-1, 3).mean(0) * rng.uniform(.9, 1.15)
    amount = rng.uniform(.15, .4)
    out = out * (1 - amount) + veil * amount
    quality = int(rng.integers(70, 91))
    ok, data = cv2.imencode('.jpg', np.clip(out, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError('JPEG encoding failed')
    return data, dict(blur_sigma=round(sigma, 2), veil=round(amount, 2), jpeg=quality)


def augment(dataset, copies=1, seed=0):
    dataset = Path(dataset)
    images, labels = dataset / 'images' / 'train', dataset / 'labels' / 'train'
    if not images.is_dir():
        raise ValueError(f'{images} not found; give the folder made by label_tool.py export')
    sources = sorted(p for p in images.glob('*.jpg') if SUFFIX not in p.stem)
    if any(SUFFIX in p.stem for p in images.glob('*.jpg')):
        raise ValueError(f'{dataset} already has hazy copies')
    rng = np.random.default_rng(seed)
    made = 0
    for path in sources:
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f'Cannot read {path}')
        for k in range(copies):
            data, _ = hazy(image, rng)
            stem = f'{path.stem}{SUFFIX}{k}'
            (images / f'{stem}.jpg').write_bytes(data.tobytes())
            shutil.copyfile(labels / f'{path.stem}.txt', labels / f'{stem}.txt')
            made += 1
    summary = dataset / 'summary.json'
    if summary.exists():
        info = json.loads(summary.read_text())
        info['haze'] = dict(copies_per_train_image=copies, seed=seed, images_added=made)
        summary.write_text(json.dumps(info, indent=2) + '\n')
    return made


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--copies', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    if not 1 <= args.copies <= 5:
        parser.error('--copies must be between 1 and 5')
    try:
        print(f'{augment(args.dataset, args.copies, args.seed)} hazy training images added to {args.dataset}')
    except (RuntimeError, ValueError, OSError) as error:
        print(f'Failed: {error}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
