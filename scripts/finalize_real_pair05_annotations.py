"""Freeze independently reviewed real labels and exclude uncertain frames from all lists."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import yaml
from train_real_pair05 import file_sha, reviewed_targets, require_reviewed, ROOT


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',type=Path,default=ROOT/'data/real_pair05_v1')
    args=ap.parse_args();dataset=args.dataset.resolve()
    source=dataset/'sources.json';manifest=json.loads(source.read_text(encoding='utf-8'))
    if manifest.get('annotations_frozen'):
        raise ValueError('Annotations already frozen; retain this experiment and use a new dataset for corrections')
    for record in manifest['source_videos'].values():
        if file_sha(Path(record['path']))!=record['sha256']:
            raise ValueError('Original source video changed')
    active,excluded,audit=[],[],[]
    for original in manifest['sources']:
        row=dict(original);meta=json.loads((dataset/row['meta']).read_text(encoding='utf-8'))
        status=meta.get('annotation_status')
        if status=='excluded':
            row.update(annotation_status='excluded',exclusion_reason=meta['reason']);excluded.append(row);continue
        if status!='reviewed':
            raise ValueError('Pending annotation: '+row['stem'])
        if file_sha(dataset/row['image'])!=row['image_sha256']:
            raise ValueError('Source image changed: '+row['stem'])
        targets,exclusions,shape,method,quality=reviewed_targets(dataset,row,True)
        if min(quality.values(),default=1)<.95:
            raise ValueError('Polygon/raw mask mismatch requires review: '+row['stem'])
        row['annotation_status']='reviewed'
        row['annotation_hashes']={kind:file_sha(dataset/row[kind]) for kind in ('meta','mask','label')}
        active.append(row)
        audit.append({'stem':row['stem'],'split':row['split'],'instances':len(targets),'shape_hw':list(shape),
                      'polygon_mask_iou':quality,'annotation_method':method,'excluded_targets':exclusions})
    groups,gap,hashes=require_reviewed(active,4.5)
    pending=dataset/'sources_pending.json'
    if pending.exists():raise FileExistsError('Pending source backup exists')
    shutil.copy2(source,pending)
    for split,rows in groups.items():
        (dataset/f'{split}_images.txt').write_text('\n'.join('./'+row['image'] for row in rows)+'\n',encoding='utf-8')
    config=yaml.safe_load((dataset/'dataset.yaml').read_text(encoding='utf-8'))
    config.update({split:f'{split}_images.txt' for split in groups})
    (dataset/'dataset.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    manifest.update(sources=active,excluded_sources=excluded,annotations_frozen=True,
                    annotation_review='Assistant independent raw-image annotation and visual checks; not expert-labelled ground truth.')
    source.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    report={'reviewed_counts':dict(Counter(row['split'] for row in active)),
            'eligible_instance_counts':{s:sum(row['instances'] for row in audit if row['split']==s) for s in groups},
            'excluded_frames':len(excluded),'gap_seconds':gap,'source_videos_sha256':hashes,
            'sources_sha256':file_sha(source),'records':audit,
            'note':'Uncertain frames remain on disk but appear in no training/validation/test image list. Test annotations are independently checked before test model inference.'}
    (dataset/'annotation_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='records'},ensure_ascii=False))


if __name__=='__main__':main()
