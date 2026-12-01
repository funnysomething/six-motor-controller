# Exploratory analysis behind docs/underwater-cv-redesign.md. Run from a scratch directory; outputs go to the cwd.
from pathlib import Path
ROOT=str(Path(__file__).resolve().parents[3])
import cv2,numpy as np,json,collections
R=ROOT+'/camera_results/'
c=cv2.VideoCapture(R+'underwater_test1.mp4');i=0;rows=[]
prev=None
while True:
    ok,f=c.read()
    if not ok:break
    h=cv2.cvtColor(f,cv2.COLOR_BGR2HSV);g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
    sg=cv2.resize(g,(320,180))
    d=None if prev is None else cv2.absdiff(sg,prev).mean();prev=sg
    H,SS,V=h[...,0],h[...,1],h[...,2]
    red=((H<=10)|(H>=172))&(SS>=140)&(V>=70)
    rows.append(dict(i=i,t=c.get(cv2.CAP_PROP_POS_MSEC)/1e3,lap=float(cv2.Laplacian(g,cv2.CV_64F).var()),mean=float(g.mean()),sat=float((f.max(2)>=250).mean()),satG=float((f[...,1]>=250).mean()),white=float(((SS<=60)&(V>=160)).mean()),red=float(red.mean()),diff=None if d is None else float(d),cast=[float(x) for x in f.reshape(-1,3).mean(0)]))
    i+=1
json.dump(rows,open('m.json','w'))
def q(k):
    a=np.array([r[k] for r in rows if r[k] is not None]);print(k,np.round(np.percentile(a,[1,10,50,90,99]),4))
for k in('lap','mean','sat','satG','white','red','diff'):q(k)
t=np.array([r['t'] for r in rows]);dt=np.diff(t);print(len(t),'dt',np.percentile(dt,[0,1,50,99,100]),(dt>.15).sum())
print('cast BGR',np.mean([r['cast'] for r in rows],0)); d=np.array([r['diff'] for r in rows[1:]]);print('dup frames',(d<.05).sum(), 'still(<0.7)',(d<.7).sum())
l=np.array([r['lap'] for r in rows]);print('top lap',np.argsort(-l)[:12],np.sort(l)[-12:])
