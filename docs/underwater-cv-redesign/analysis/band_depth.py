# Does a 3 in (76 mm) band fit frame 978, and what does a wrong depth cost? f=980 (dome).
import numpy as np
from cylinder_fit import two,lm,rim,axis,dist
f=980
for w in(None,76.2,90,100,112,125):
    best=None
    for yaw in(.5,.8,1.1):
        z=f*304.8/665
        p0=[61*z/f/100,0,z/100,yaw,0]+([1.2] if w is None else [])
        p,r,_=lm(two(f,w),p0,60)
        if best is None or r@r<best[1]@best[1]:best=(p,r)
    p,r=best;print('depth',w if w else 'free -> %.0f'%(p[5]*100),'rms %.2f max %.1f px'%(np.sqrt(r@r/len(r)),abs(r).max()),'yaw %.1f'%np.degrees(p[3]),'z %.0f'%(p[2]*100),flush=True)
rng=np.random.default_rng(1)
def mc(z,yaw,wt,wm,N=30):
    e=[];q=[];fl=0
    n=axis(np.radians(yaw),0);C=np.array([0,0,z],float)
    for _ in range(N):
        o=[]
        for k in(0,1):
            c=rim(C+k*wt*n,n,f)[rng.choice(720,48,False)];c=c[(abs(c[:,0]-640)<636)&(abs(c[:,1]-360)<476)];o.append(c+rng.normal(0,2,c.shape))
        fun=lambda p:np.concatenate([dist(o[k],rim(p[:3]*100+k*wm*axis(p[3],p[4]),axis(p[3],p[4]),f)) for k in(0,1)])
        s=[]
        for g in(1,-1):
            p,r,_=lm(fun,[*(C/100),g*np.radians(yaw)+.02,.02],25);s.append((r@r,p))
        p=min(s,key=lambda a:a[0])[1];d=np.degrees(np.arccos(min(1,abs(axis(p[3],p[4])@n))));e.append(d);fl+=d>max(8,yaw);q.append(np.hypot(*(p[:2]*100-C[:2])));
    return 'axis med %.1f p90 %.1f deg, lateral p90 %.1f mm, wrong %d%%'%(np.median(e),np.percentile(e,90),np.percentile(q,90),100*fl/N)
for wt,wm in((76.2,76.2),(76.2,112),(112,76.2)):
    for z in(500,1000):
        for yaw in(5,20):print('true',wt,'assumed',wm,'z',z,'yaw',yaw,mc(z,yaw,wt,wm),flush=True)
