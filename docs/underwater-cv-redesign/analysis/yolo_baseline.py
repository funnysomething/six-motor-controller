# Exploratory analysis behind docs/underwater-cv-redesign.md. Run from a scratch directory; outputs go to the cwd.
from pathlib import Path
ROOT=str(Path(__file__).resolve().parents[3])
import json,sys
from ultralytics import YOLO
R=ROOT+'/'
m=YOLO(R+'testudo_training/runs/testudo-3/weights/best.pt')
out=[]
for i,r in enumerate(m.predict(R+'camera_results/underwater_test1.mp4',stream=True,conf=.05,imgsz=640,device='mps',verbose=False)):
    out.append([[*map(float,b.xyxy[0]),float(b.conf)] for b in r.boxes])
json.dump(out,open('yolo.json','w'));print(len(out))
