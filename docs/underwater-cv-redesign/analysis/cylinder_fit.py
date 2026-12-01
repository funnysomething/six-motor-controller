# Exploratory analysis behind docs/underwater-cv-redesign.md. Run from a scratch directory; outputs go to the cwd.
from pathlib import Path
ROOT=str(Path(__file__).resolve().parents[3])
import numpy as np,cv2
r0=152.4
near=np.array([(540,330),(548,230),(680,15),(790,80),(835,170),(855,235),(862,320),(850,480),(800,600),(700,680),(620,625),(560,520)],float)
far=np.array([(690,370),(700,270),(735,165),(795,90),(715,490),(790,605),(1088,350),(1080,260),(1055,170),(1020,110),(940,60),(1075,440)],float)
th=np.linspace(0,2*np.pi,721)[:-1]
def basis(n):
    a=np.array([0,1,0]) if abs(n[1])<.9 else np.array([1,0,0]);u=np.cross(a,n);u/=np.linalg.norm(u);return u,np.cross(n,u)
def axis(yaw,el):return np.array([np.sin(yaw)*np.cos(el),-np.sin(el),np.cos(yaw)*np.cos(el)])
def rim(C,n,f,r=r0):
    u,v=basis(n);P=C+r*(np.cos(th)[:,None]*u+np.sin(th)[:,None]*v)
    z=np.maximum(P[:,2:],1);return f*P[:,:2]/z+[640,360]
def dist(pts,c):  # normal signed distance to nearest segment pt
    d=pts[:,None]-c[None];k=(d**2).sum(2).argmin(1);t=np.roll(c,-1,0)-np.roll(c,1,0);t=t[k]/np.linalg.norm(t[k],axis=1)[:,None];dd=pts-c[k]
    return dd[:,0]*-t[:,1]+dd[:,1]*t[:,0]
def lm(fun,p,it=80):
    p=np.array(p,float);lam=1e-2;r=fun(p);sc=np.maximum(np.abs(p),.1)
    for _ in range(it):
        J=np.stack([(fun(p+e)-r)/h for e,h in((np.eye(len(p))[i]*1e-4*sc[i],1e-4*sc[i]) for i in range(len(p)))],1)
        A=J.T@J;st=np.linalg.solve(A+lam*np.diag(np.diag(A)+1e-12),-J.T@r);r2=fun(p+st)
        if r2@r2<r@r:p=p+st;r=r2;lam=max(lam/4,1e-9)
        else:lam*=4
        if lam>1e9:break
    return p,r,J
def two(f,w=None):
    def fun(p):
        C=p[:3]*100;n=axis(p[3],p[4]);ww=p[5]*100 if w is None else w
        return np.r_[dist(near,rim(C,n,f)),dist(far,rim(C+ww*n,n,f))]
    return fun
if __name__=='__main__':
    for f in(900,980,1100,1200,1306,1400,1500):
        best=None
        for yaw in(.3,.6,.9,1.2,-.3,-.9):
            z=f*304.8/665
            p,r,J=lm(two(f),[ (701-640)*z/f/100,0,z/100,yaw,0,1.2])
            if best is None or r@r<best[1]@best[1]:best=(p,r,J)
        p,r,J=best;print(f,'rms %.2f max %.1f'%(np.sqrt((r@r)/len(r)),abs(r).max()),'C mm',np.round(p[:3]*100,0),'yaw %.1f el %.1f'%tuple(np.degrees(p[3:5])),'depth %.0f'%(p[5]*100))
    # overlay
    f=1306;best=None
    for yaw in(.3,.6,.9,1.2):
        z=f*304.8/665;p,r,J=lm(two(f),[.3,0,z/100,yaw,0,1.2])
        if best is None or r@r<best[1]@best[1]:best=(p,r)
    p=best[0];cap=cv2.VideoCapture(ROOT+'/camera_results/underwater_test1.mp4')
    for _ in range(979):im=cap.read()[1]
    n=axis(p[3],p[4])
    for C,col in((p[:3]*100,(0,255,0)),(p[:3]*100+p[5]*100*n,(255,0,255))):cv2.polylines(im,[np.round(rim(C,n,f)).astype(np.int32)],True,col,3)
    cv2.imwrite('fit978.png',im)
