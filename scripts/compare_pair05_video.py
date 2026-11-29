"""Bounded, local baseline/selected inference video; never uses annotation masks.

Exports private user-footage comparisons only after a frozen model selection.
The selected alias is verified by SHA256. No network upload is performed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def draw(frame,result):
    canvas=frame.copy();records=[]
    masks=result.masks.data.cpu().numpy()>.5 if result.masks is not None else []
    for i,box in enumerate(result.boxes):
        cls=int(box.cls.item());confidence=float(box.conf.item())
        color=(255,210,0) if cls==4 else (0,150,255)
        x1,y1,x2,y2=np.rint(box.xyxy[0].cpu().numpy()).astype(int)
        if i<len(masks):
            mask=masks[i]
            if mask.shape!=frame.shape[:2]:raise ValueError('Retina mask coordinate mismatch')
            canvas[mask]=(canvas[mask]*.75+np.array(color)*.25).astype(np.uint8)
            contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas,contours,-1,color,2)
        cv2.rectangle(canvas,(x1,y1),(x2,y2),color,2)
        cv2.putText(canvas,f'{cls+1:02d} {confidence:.2f}',(max(0,x1),max(24,y1-7)),0,.7,color,2)
        records.append({'class_1based':cls+1,'confidence':confidence,'box':[int(v) for v in (x1,y1,x2,y2)]})
    return canvas,records


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--selected',type=Path,required=True)
    ap.add_argument('--selection',type=Path,required=True)
    ap.add_argument('--baseline',type=Path,default=ROOT/'final_results/pair05_occlusion_best.pt')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--fps',type=float,default=5.)
    args=ap.parse_args()
    if not 1<=args.fps<=10:ap.error('Use 1..10 sampled fps')
    for field in ('source','selected','selection','baseline'):
        setattr(args,field,getattr(args,field).resolve(strict=True))
    selection=json.loads(args.selection.read_text(encoding='utf-8'))
    if sha(args.selected)!=selection['selected_sha256']:
        raise ValueError('Selected checkpoint differs from frozen selection')
    output=args.output.resolve()
    if not output.is_relative_to(ROOT/'final_results') or not any(p.startswith('real_pair05') for p in output.parts):
        raise ValueError('Keep real imagery in ignored final_results/real_pair05* directories')
    if output.exists() and any(output.iterdir()):raise FileExistsError('Comparison exists; choose another output')
    output.mkdir(parents=True,exist_ok=True)
    from train_real_pair05 import offline
    offline(output)
    from ultralytics import YOLO
    models=[YOLO(str(args.baseline)),YOLO(str(args.selected))]
    cap=cv2.VideoCapture(str(args.source));fps=cap.get(cv2.CAP_PROP_FPS);count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or not 0<fps or count/fps>120:raise ValueError('Require a decodable video of at most120s')
    stride=max(1,round(fps/args.fps));output_fps=fps/stride
    writer=None;records=[];frame_id=0;started=time.monotonic()
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            current=frame_id;frame_id+=1
            if current%stride:continue
            if len(records)>=600:raise RuntimeError('600-frame export limit exceeded')
            record={'source_frame':current,'timestamp_s':current/fps}
            panes=[]
            for title,model in zip(('BASELINE','SELECTED'),models):
                result=model.predict(frame,conf=.35,iou=.7,classes=[4,5],retina_masks=True,imgsz=640,device='0',verbose=False)[0]
                canvas,detections=draw(frame,result);record[title.lower()]=detections
                new_height=round(canvas.shape[0]*480/canvas.shape[1]);new_height+=new_height%2
                pane=np.zeros((new_height+54,480,3),np.uint8)
                pane[54:]=cv2.resize(canvas,(480,new_height))
                cv2.putText(pane,title+f'   t={current/fps:.1f}s',(12,25),0,.65,(255,255,255),2)
                cv2.putText(pane,'actual predictions | conf 0.35',(12,45),0,.43,(190,190,190),1)
                panes.append(pane)
            combined=np.hstack(panes)
            if writer is None:
                writer=cv2.VideoWriter(str(output/'comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),output_fps,(combined.shape[1],combined.shape[0]))
                if not writer.isOpened():raise RuntimeError('Cannot open local MP4 writer')
            writer.write(combined);records.append(record)
            # Fixed five-second sampling for review, chosen independently of predictions.
            if len(records)==1 or current//round(fps*5)!=(current-stride)//round(fps*5):
                cv2.imwrite(str(output/f'comparison_{current/fps:05.1f}s.jpg'),combined)
            if len(records)%50==0:print(f'Exported {len(records)} comparison frames',flush=True)
    finally:
        cap.release()
        if writer is not None:writer.release()
    report={'completed':frame_id==count,'source_video_sha256':sha(args.source),'baseline_sha256':sha(args.baseline),
            'selected_sha256':sha(args.selected),'selection_sha256':sha(args.selection),'original_frames':count,
            'decoded_frames':frame_id,'output_frames':len(records),'output_fps':output_fps,'elapsed_s':time.monotonic()-started,
            'contains_real_footage':True,'privacy':'local only; no publication','ground_truth_input':False,
            'note':'Visualization after frozen selection; neither inference nor selected examples are an independent accuracy benchmark.',
            'frames':records}
    (output/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='frames'}),flush=True)


if __name__=='__main__':main()
