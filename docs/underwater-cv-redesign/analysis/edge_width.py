# Exploratory analysis behind docs/underwater-cv-redesign.md. Run from a scratch directory; outputs go to the cwd.
from pathlib import Path
ROOT=str(Path(__file__).resolve().parents[3])
import cv2,numpy as np,json,glob
from pathlib import Path
R=ROOT+'/'
def esw(g,n=400):
    # 10-90 width along gradient for strongest edges
    g=g.astype(np.float32);s=cv2.GaussianBlur(g,(0,0),1.5)
    gx=cv2.Sobel(s,cv2.CV_32F,1,0)/8;gy=cv2.Sobel(s,cv2.CV_32F,0,1)/8;m=np.hypot(gx,gy)
    m[:40]=0;m[-40:]=0;m[:,:40]=0;m[:,-40:]=0
    out=[];mm=m.copy()
    for _ in range(60):
        y,x=np.unravel_index(mm.argmax(),mm.shape)
        if mm[y,x]<1:break
        cv2.circle(mm,(int(x),int(y)),25,0,-1)
        d=np.array([gx[y,x],gy[y,x]])/m[y,x];t=np.arange(-30,31)
        xs=(x+d[0]*t).astype(np.float32);ys=(y+d[1]*t).astype(np.float32)
        p=cv2.remap(g,xs[None],ys[None],cv2.INTER_LINEAR)[0]
        c=30;lo=hi=c
        while lo>0 and p[lo-1]<p[lo]+.3:lo-=1
        while hi<60 and p[hi+1 if hi<60 else 60]>p[hi]-.3:
            hi+=1
            if hi>=60:break
        a,b=p[lo],p[hi]
        if b-a<30:continue
        seg=p[lo:hi+1];q1=np.argmax(seg>a+.1*(b-a));q9=np.argmax(seg>a+.9*(b-a));out.append(q9-q1)
    return out
frames=set(np.linspace(5,2300,60).astype(int).tolist())
c=cv2.VideoCapture(R+'camera_results/underwater_test1.mp4');i=0;W=[];T=[]
while True:
    ok,f=c.read()
    if not ok:break
    if i in frames:
        g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY);w=esw(g);W+=w;T.append(np.median(w) if w else np.nan)
    i+=1
print('UW edge 10-90 width px @1280',np.percentile(W,[10,25,50,75,90]),len(W),'best frames',np.nanpercentile(T,[0,10,50]))
D=[]
for p in sorted(glob.glob(R+'datasets/testudo/images/val/*'))[:20]:
    im=cv2.imread(p);print(im.shape) if not D else 0
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);D.append((cv2.Laplacian(g,cv2.CV_64F).var(),np.median(esw(g))))
print('dry lap,esw',np.median(D,0))
