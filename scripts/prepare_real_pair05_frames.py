"""Extract a bounded, temporally separated real-video annotation set; no inference.

This v1 protocol uses a longer handling video for train/validation and a distinct
short, clean video for held-out testing. All extracted annotations start pending.
The two clips can share a session: this is not a new-environment benchmark.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--handling-video', type=Path, required=True)
    ap.add_argument('--clean-video', type=Path, required=True)
    ap.add_argument('--output', type=Path, default=ROOT / 'data/real_pair05_v1')
    args = ap.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'data'):
        raise ValueError('Keep this private dataset under project data/')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Refusing to overwrite an existing annotation set')
    schedule = {'train': ('video02', np.arange(.5, 36.51, 1.5)),
                'val': ('video02', np.arange(41., 50.01, 1.5)),
                'test': ('video01', np.arange(.5, 8.51, 1.))}
    videos, rows = {}, []
    for video_id, source in (('video01', args.clean_video), ('video02', args.handling_video)):
        source = source.resolve(strict=True)
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise RuntimeError(f'Cannot decode {source.name}')
        fps, count = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError('Invalid source fps')
        videos[video_id] = {'path': str(source), 'sha256': digest(source), 'fps': fps,
                            'frame_count': count, 'duration_s': count / fps}
        for split, (owner, times) in schedule.items():
            if owner != video_id:
                continue
            for folder in ('images', 'masks', 'labels', 'meta'):
                (output / folder / split).mkdir(parents=True, exist_ok=True)
            for requested in times:
                frame_index = int(round(float(requested) * fps))
                if not 0 <= frame_index < count:
                    raise ValueError('Video is too short for this predeclared v1 protocol')
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f'Cannot decode requested frame {frame_index}')
                stem = f'{video_id}_f{frame_index:06d}'
                image = f'images/{split}/{stem}.png'
                if not cv2.imwrite(str(output / image), frame):
                    raise RuntimeError('PNG save failed')
                rows.append({'stem': stem, 'split': split, 'image': image,
                             'mask': f'masks/{split}/{stem}.png', 'meta': f'meta/{split}/{stem}.json',
                             'label': f'labels/{split}/{stem}.txt', 'video_id': video_id,
                             'frame_index': frame_index, 'timestamp_s': frame_index / fps,
                             'requested_timestamp_s': float(requested),
                             'source_video_sha256': videos[video_id]['sha256'],
                             'image_sha256': digest(output / image), 'annotation_status': 'pending',
                             'width': frame.shape[1], 'height': frame.shape[0]})
        capture.release()
    manifest = {'version': 1, 'source_videos': videos, 'sources': rows,
                'split_policy': {'train': 'handling video 0.5..36.5s', 'val': 'handling video 41..50s',
                                 'test': 'entire separate clean video; 0.5..8.5s at 1fps',
                                 'minimum_requested_train_val_gap_s': 4.5,
                                 'limitations': 'Same background/session; validation is temporal within one recording. Test does not independently validate hand occlusion.'},
                'annotation_policy': 'Independent visible-mask annotation from raw pixels, visually reviewed; no model outputs as truth. Pending rows cannot train.'}
    (output / 'sources.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    classes = yaml.safe_load((ROOT / 'configs/demo_classes.yaml').read_text(encoding='utf-8'))
    config = {'path': str(output), 'train': 'images/train', 'val': 'images/val', 'test': 'images/test',
              'nc': 20, 'names': classes['names']}
    (output / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding='utf-8')
    print(json.dumps({'frames': len(rows), 'split_counts': {s: sum(r['split'] == s for r in rows) for s in schedule},
                      'annotation_status': 'pending', 'output': str(output)}))


if __name__ == '__main__':
    main()
