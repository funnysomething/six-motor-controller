# Exploratory analysis behind docs/underwater-cv-redesign.md. Run from a scratch directory; outputs go to the cwd.
from pathlib import Path
ROOT=str(Path(__file__).resolve().parents[3])
import numpy as np,warnings;warnings.filterwarnings('ignore')
from cylinder_fit import rim,axis,dist,lm,th
rng=np.random.default_rng(0);W=112.;f=980  # dome
def run(z,yaw,sig,clip,two,H=720,N=40,bias=0):
    en=[];ep=[];flip=0;fail=0;amb=0;edge=0
    for _ in range(N):
        C=np.array([0.,0,z]);
        if clip:C=np.array([60.,-60.,z])
        n=axis(np.radians(yaw),0);obs=[]
        for k in range(2 if two else 1):
            c=rim(C+k*W*n,n,f)[rng.choice(720,48,replace=False)]
            v=(abs(c[:,0]-640)<636)&(abs(c[:,1]-360)<H/2-4);c=c[v]
            obs.append(c+rng.normal(0,sig,c.shape)+ (rng.normal(0,bias,(1,2)) if bias else 0))
        tot=sum(map(len,obs))
        if tot<10:fail+=1;continue
        edge+=tot
        def fun(p):
            C2=p[:3]*100;m=axis(p[3],p[4]);return np.concatenate([dist(o,rim(C2+k*W*m,m,f)) if len(o) else np.zeros(0) for k,o in enumerate(obs)])
        sols=[]
        for s in(1,-1):
            try:p,r,_=lm(fun,[*(C/100),s*np.radians(yaw)+.02,0.02],25);sols.append((r@r,p))
            except Exception:pass
        if not sols:fail+=1;continue
        sols.sort(key=lambda x:x[0]);p=sols[0][1]
        wr=len(sols)>1 and np.degrees(np.arccos(np.clip(axis(*sols[0][1][3:])@axis(*sols[1][1][3:]),-1,1)))>3 and (sols[1][0]-sols[0][0])/sig**2<9
        amb+=wr
        e=np.degrees(np.arccos(np.clip(abs(axis(p[3],p[4])@n),0,1)));flip+=e>max(8,yaw)
        en.append(e);ep.append(np.linalg.norm(p[:3]*100-C))
    k=N-fail
    return 'n-err med %.1f p90 %.1f deg | pos med %.0f p90 %.0f mm | wrong-branch %d%% ambiguous %d%% fail %d'%(np.median(en),np.percentile(en,90),np.median(ep),np.percentile(ep,90),100*flip/k,100*amb/k,fail) if k else 'all fail'
for z in(500,800,1200):
  for yaw in(5,15,30):
    for clip in(0,1):
        if z!=500 and clip:continue
        for two in(0,1):print(z,yaw,'clip' if clip else 'full','two' if two else 'one',run(z,yaw,2,clip,two),flush=True)
