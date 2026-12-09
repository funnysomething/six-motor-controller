#!/usr/bin/env python3
"""Compare two evaluate_seg.py summaries from the same split: the deployed model and a retrained one.

Fails (exit 1) when the retrained model finds fewer statues, adds false statues, or outlines them worse,
beyond a tolerance of `--slack` frames. Prints the change for every class so hoop gains are visible.

  seg_gate.py OLD/summary.json NEW/summary.json [--slack 1] [--iou-drop 0.03]
"""

import argparse
import json
from pathlib import Path
import sys

CLASSES = ('testudo', 'hoop_inside', 'hoop_outside', 'hoop_opening')


def load(path):
    summary = json.loads(Path(path).read_text())
    if 'masks_at_iou_50' not in summary:
        raise ValueError(f'{path} is not an evaluate_seg.py summary')
    return summary


def problems(old, new, slack=1, iou_drop=.03):
    if old.get('split') != new.get('split'):
        return [f"different splits: {old.get('split')} and {new.get('split')}"]
    a, b = old['masks_at_iou_50']['testudo'], new['masks_at_iou_50']['testudo']
    if a['found'] + a['missed'] != b['found'] + b['missed']:
        return ['the two summaries count a different number of labelled statues: not the same dataset']
    found = []
    if b['found'] < a['found'] - slack:
        found.append(f"testudo found {a['found']} -> {b['found']}")
    if b['false'] > a['false'] + slack:
        found.append(f"testudo false {a['false']} -> {b['false']}")
    if a.get('median_iou') is not None and (b.get('median_iou') or 0) < a['median_iou'] - iou_drop:
        found.append(f"testudo median IoU {a['median_iou']} -> {b.get('median_iou')}")
    empty_a, empty_b = old['empty_scenes'], new['empty_scenes']
    if empty_b['model_frames_with_statue'] > empty_a['model_frames_with_statue'] + slack:
        found.append(f"statue seen in empty scenes {empty_a['model_frames_with_statue']} -> {empty_b['model_frames_with_statue']}")
    return found


def table(old, new):
    rows = ['class          found     missed    false     recall        median IoU']
    for c in CLASSES:
        a, b = old['masks_at_iou_50'][c], new['masks_at_iou_50'][c]
        rows.append(f"{c:<14} {a['found']:>3}->{b['found']:<4} {a['missed']:>3}->{b['missed']:<4} {a['false']:>3}->{b['false']:<4} "
                    f"{a['recall']:.3f}->{b['recall']:.3f}  {a.get('median_iou')}->{b.get('median_iou')}")
    if old.get('hoop_pose') and new.get('hoop_pose'):
        for key in ('regions_found', 'started', 'solver_accepted', 'axis_valid', 'accepted_without_hoop'):
            rows.append(f"hoop pose {key:<22} {old['hoop_pose'][key]} -> {new['hoop_pose'][key]}")
    return '\n'.join(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('old', type=Path)
    parser.add_argument('new', type=Path)
    parser.add_argument('--slack', type=int, default=1, help='statue frames the new model may lose or add')
    parser.add_argument('--iou-drop', type=float, default=.03)
    args = parser.parse_args(argv)
    old, new = load(args.old), load(args.new)
    print(table(old, new))
    found = problems(old, new, args.slack, args.iou_drop)
    for problem in found:
        print(f'TESTUDO REGRESSION: {problem}', file=sys.stderr)
    print('Gate passed: testudo is no worse.' if not found else 'Gate failed: keep the deployed model.')
    return 1 if found else 0


if __name__ == '__main__':
    raise SystemExit(main())
