#!/usr/bin/env python3
"""Retrain the deployed 4-class segmentation model for better hoop masks, keeping Testudo as it is.

Runs on the training machine (Linux or WSL with an NVIDIA GPU), from the repo root, in the environment that
scripts/vision/setup-wsl-training.sh makes. Steps, stopping at the first failure:

1. export the labelled sessions named in the split file to a YOLO dataset (label_tool.py export)
2. add blurred, hazy copies of the training images (augment_haze.py)
3. fine-tune from the deployed model's float weights (train_seg.py --weights ... --freeze ... --lr0 ...)
4. score the deployed model and the new one on the same validation frames (evaluate_seg.py)
5. refuse the new model if Testudo got worse (seg_gate.py)
6. export the new model for the IMX500 (export_imx500.py, 640x480 input, calibrated on train images)

  retrain_hoop_seg.py --split datasets/underwater/hoop_retrain_split.json --name hoop_seg_v2

Results: testudo_training/runs/NAME (training), NAME/eval_deployed, NAME/eval_new, and NAME_imx with best.pt and
best_imx_model/ in the same layout as runs/underwater_seg_trial_imx. The exported dataset goes to
~/hoop-seg-data/NAME (outside the repo; it is rebuilt from the sessions).
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
DEPLOYED = ROOT / 'testudo_training/runs/underwater_seg_trial_imx/best.pt'


def run(step, command):
    print(f'\n=== {step}\n$ {" ".join(map(str, command))}', flush=True)
    result = subprocess.run([str(c) for c in command], cwd=ROOT)
    if result.returncode:
        raise SystemExit(f'Stopped: {step} failed (exit {result.returncode})')


def load_split(path):
    split = json.loads(Path(path).read_text())
    for key in ('train', 'val'):
        if not split.get(key):
            raise SystemExit(f'{path}: "{key}" must list at least one session folder')
    sessions = [s for key in ('train', 'val', 'test') for s in split.get(key, [])]
    missing = [s for s in sessions if not (ROOT / s / 'frames').is_dir()]
    if missing:
        raise SystemExit(f'Session folders not found (pull the branch?): {", ".join(missing)}')
    return split


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--split', type=Path, required=True, help='JSON with "train", "val" (and "test") session folders')
    parser.add_argument('--name', required=True, help='run name, for example hoop_seg_v2')
    parser.add_argument('--weights', type=Path, default=DEPLOYED, help='starting weights (default: the deployed model)')
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--freeze', type=int, default=10, help='layers kept fixed; 10 = backbone, 0 = train all')
    parser.add_argument('--lr0', type=float, default=.0005)
    parser.add_argument('--haze-copies', type=int, default=1, help='0 to skip the hazy copies')
    parser.add_argument('--device', default='0')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--data-root', type=Path, default=Path.home() / 'hoop-seg-data')
    parser.add_argument('--skip-export', action='store_true', help='stop after the gate')
    args = parser.parse_args(argv)
    split = load_split(args.split)
    py = sys.executable
    runs = ROOT / 'testudo_training/runs'
    out, packed = runs / args.name, runs / f'{args.name}_imx'
    dataset = args.data_root / args.name
    for path in (out, packed, dataset):
        if path.exists():
            raise SystemExit(f'{path} exists; choose another --name or delete it')

    export = [py, 'scripts/vision/label_tool.py', 'export', dataset, '--train', *split['train'], '--val', *split['val']]
    run('export labelled sessions', export + (['--test', *split['test']] if split.get('test') else []))
    if args.haze_copies:
        run('add hazy copies', [py, 'scripts/vision/augment_haze.py', dataset, '--copies', args.haze_copies])
    run('fine-tune', [py, 'testudo_training/train_seg.py', '--data', dataset / 'data.yaml', '--weights', args.weights,
                      '--epochs', args.epochs, '--batch', args.batch, '--freeze', args.freeze, '--lr0', args.lr0,
                      '--device', args.device, '--workers', args.workers, '--name', args.name])
    new = out / 'weights/best.pt'
    for label, model in (('deployed', args.weights), ('new', new)):
        run(f'evaluate {label} model', [py, 'scripts/vision/evaluate_seg.py', model, dataset, '--split', 'val',
                                         '--device', args.device, '--output', out / f'eval_{label}'])
    run('Testudo gate', [py, 'scripts/vision/seg_gate.py', out / 'eval_deployed/summary.json', out / 'eval_new/summary.json'])
    (out / 'split.json').write_text(json.dumps(split, indent=2) + '\n')
    if args.skip_export:
        return 0
    run('IMX500 export', [py, 'testudo_training/export_imx500.py', '--weights', new, '--data', dataset / 'data.yaml',
                          '--imgsz', 480, 640, '--calibration-split', 'train'])
    packed.mkdir()
    shutil.copy2(new, packed / 'best.pt')
    shutil.move(str(new.parent / 'best_imx_model'), str(packed / 'best_imx_model'))
    print(f'\nDone. Camera model: {packed / "best_imx_model"}\n'
          f'On the Pi: IMX500_SEG_MODEL_DIR=$PWD/{packed.relative_to(ROOT)}/best_imx_model raspberry_pi/run_imx500_seg.sh --check')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
