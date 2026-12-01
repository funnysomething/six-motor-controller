# Hull outline read from the CAD slide (inches, +/-0.06), hoop clearance, thin-dome focus and sonar heading sensitivity.
# Axes: x right in the front view, y up, z back from the dome tip; origin on the tube axis.
import math
import numpy as np
P=[]
def box(x0,x1,y0,y1,z0,z1):P.extend((x,y,z) for x in(x0,x1) for y in(y0,y1) for z in(z0,z1))
def cyl(x,y,r,z0,z1):   # axis along z
    P.extend((x+r*math.cos(a),y+r*math.sin(a),z) for a in np.linspace(0,2*math.pi,48) for z in(z0,z1))
def vert(x,z,r,y0,y1):  # axis along y
    P.extend((x+r*math.cos(a),y,z+r*math.sin(a)) for a in np.linspace(0,2*math.pi,48) for y in(y0,y1))
def lat(y,z,r,x0,x1):   # axis along x
    P.extend((x,y+r*math.cos(a),z+r*math.sin(a)) for a in np.linspace(0,2*math.pi,48) for x in(x0,x1))
for s in(-1,1):
    vert(s*4.08,6.2,.92,-.97,1.0); vert(s*4.08,6.2,.75,2.05,2.70)   # front vertical thrusters
    cyl(s*4.08,0,.95,11.1,13.0);   cyl(s*4.08,0,.75,9.4,10.0)       # rear horizontal thrusters
vert(0,16.0,.92,-.97,1.0); vert(0,16.0,.75,2.05,2.75); box(-3.43,3.43,-.4,.4,13,16)  # tail
lat(-4.0,8.55,.93,-1.0,.96); lat(-4.0,8.55,.75,2.0,2.63)            # bottom lateral thruster
box(-.32,.6,3.0,3.65,8.1,9.0); cyl(0,0,2.52,2.7,3.3); box(-.6,.6,-2.8,-2.5,2.7,3.3)
box(3.1,4.4,-1.45,.6,7.5,9.5)                                       # side ultrasonic
P=np.array(P)
def mec(q):
    c=q.mean(0)
    for k in range(1,6000):
        d=q-c;c=c+d[(d**2).sum(1).argmax()]/(k+1)
    return c,np.sqrt(((q-c)**2).sum(1).max())
def proj(yaw,pitch=0):
    a,b=map(math.radians,(yaw,pitch));z=P[:,2]-8.5
    return np.c_[P[:,0]*math.cos(a)+z*math.sin(a),P[:,1]*math.cos(b)+z*math.sin(b)]
if __name__=='__main__':
    c,r=mec(proj(0));print('square-on: min circle radius %.2f in, centre offset from tube axis x %.2f y %.2f in'%(r,*c),'margin %.1f mm'%((6-r)*25.4))
    print('margin if TUBE AXIS is centred on hoop: %.1f mm'%((6-np.hypot(*proj(0).T).max())*25.4))
    for what in('yaw','pitch'):
        for a in(0,1,2,3,4,5,6,8):
            for s in(1,-1):
                q=proj(s*a if what=='yaw' else 0,s*a if what=='pitch' else 0);print(what,s*a,'margin about fixed square-on centre %.1f mm'%((6-np.sqrt(((q-c)**2).sum(1).max()))*25.4),end=' | ')
            print()
    for n,e in(('cad +0.06in',.06),):print(n,'margin %.1f mm'%((6-r-e)*25.4))
    PXD=(4.74e-3**2/1.79)/(4056*1.55e-6/1280)
    for R in(.0381,):  # 3 in dome
        v=lambda s:1/(R+1/(.333/R+(1.333/s if s<1e9 else 0)))
        D=[(s,v(s)) for s in(.3,.5,1,2,1e12)];lo,hi=v(2),v(.3);m=(lo+hi)/2
        print('R %.1f mm'%(R*1e3),['%.1f: %.0fmm far %.1f@.2m %.1f'%(s,1e3/d,PXD*d,PXD*abs(d-5)) for s,d in D],'best %.0f mm worst %.1f px'%(1e3/m,PXD*(hi-lo)/2))
    for d in(.3,.45,.6):print('sonar wall',d,'m, extra mm at heading error 3/5/10/15:',[round(1e3*d*(1/math.cos(math.radians(t))-1),1) for t in(3,5,10,15)])
    for t in(2,5,10):print('heading err',t,'-> lateral mm at 1 m, 2 m',[round(1e3*z*math.tan(math.radians(t))) for z in(1,2)])
