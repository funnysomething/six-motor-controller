# Exploratory analysis behind docs/underwater-cv-redesign.md. Run from a scratch directory; outputs go to the cwd.
from pathlib import Path
ROOT=str(Path(__file__).resolve().parents[3])
import cv2,numpy as np,json,time
R=ROOT+'/'
Y=json.load(open('yolo.json'))
def blobs(f):
    s=cv2.resize(f,(640,360),interpolation=cv2.INTER_AREA);h=cv2.cvtColor(s,cv2.COLOR_BGR2HSV)
    m=(((h[...,0]<=9)|(h[...,0]>=174))&(h[...,1]>=150)&(h[...,2]>=60)).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8));m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    n,l,st,ce=cv2.connectedComponentsWithStats(m);o=[]
    for k in range(1,n):
        x,y,w,hh,a=st[k]
        if a<800 or a/(w*hh)<.45:continue   # >=0.35% frame
        px=h[l==k];o.append(dict(box=[2*int(v) for v in(x,y,x+w,y+hh)],area=int(a)*4,S=float(px[:,1].mean()),V=float(px[:,2].mean()),fill=float(a/(w*hh))))
    return sorted(o,key=lambda b:-b['area'])
def iou(a,b):
    i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i;return i/u
c=cv2.VideoCapture(R+'camera_results/underwater_test1.mp4');i=0;B=[];T=0;tiles=[]
pick=np.linspace(10,2295,60).astype(int).tolist()
while True:
    ok,f=c.read()
    if not ok:break
    t=time.perf_counter();b=blobs(f);T+=time.perf_counter()-t;B.append(b)
    if i in pick:
        for k,x in enumerate(b):
            x0,y0,x1,y1=x['box'];cv2.rectangle(f,(x0,y0),(x1,y1),(0,255,0),4);cv2.putText(f,f"{k} S{x['S']:.0f}",(x0+5,y0+45),0,1.5,(0,255,255),4)
        for q in Y[i]:
            if q[4]>=.25:cv2.rectangle(f,(int(q[0]),int(q[1])),(int(q[2]),int(q[3])),(255,0,255),3)
        cv2.putText(f,f"#{len(tiles)} f{i}",(10,700),0,2,(255,255,0),5);tiles.append(cv2.resize(f,(480,270)))
    i+=1
json.dump(B,open('red.json','w'));print('ms',T/i*1e3)
for p in range(3):
    t=tiles[p*20:p*20+20];cv2.imwrite(f'red{p}.jpg',np.vstack([np.hstack(t[r*4:r*4+4]) for r in range(5)]))
n=np.array([len(b) for b in B]);y=np.array([sum(q[4]>=.25 for q in v) for v in Y]);print('red frames by count',np.bincount(n));print('yolo by count',np.bincount(y))
print('yolo none but red blob',((y==0)&(n>0)).sum(),'yolo but no red',((y>0)&(n==0)).sum())
ac=[q[4] for v in Y for q in v if q[4]>=.25];print('conf median',np.percentile(ac,[10,50,90]))
best=sum(1 for b,v in zip(B,Y) if b and v and max(v,key=lambda q:q[4])[4]>=.25 and iou(b[0]['box'],max(v,key=lambda q:q[4]))>.3);print('top yolo matches largest blob',best)
pr=[(b[0],b[1]) for b in B if len(b)>=2];print('pairs',len(pr),'S larger',np.median([p[0]['S'] for p in pr]),'second',np.median([p[1]['S'] for p in pr]),'V',np.median([p[0]['V'] for p in pr]),np.median([p[1]['V'] for p in pr]))
# max conf temporal flicker of yolo within frames with red blob>2% frame
big=[(i) for i,b in enumerate(B) if b and b[0]['area']>.02*921600];hit=[any(q[4]>=.25 and iou(q,B[i][0]['box'])>.3 for q in Y[i]) for i in big];print('frames big red blob',len(big),'yolo hit on largest',sum(hit))
