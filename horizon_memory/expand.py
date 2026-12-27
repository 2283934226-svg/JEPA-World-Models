import numpy as np
from lab import menu as original
# yaw, tilt shift, roll shift, local contact offset mm, thumb pose shifts, finger closure shift
variants=[
(30,-6,4, 2,0,3, -.08,.05,0,-.06),
(-35,-10,-6,-2,1,-2,.08,-.06,.08,.08),
(90,0,0, 0,-2,1,0,.04,-.06,-.04),
(-90,-3,2,1,2,4,.05,0,.06,.05),
(180,0,-3,-1,0,6,-.05,-.04,.03,-.08)]
def menu(i):
    a=original(i)
    out=[a]
    for yaw,tilt,roll,x,y,z,*finger in variants:
        b=a.copy()
        b[:,10]=(b[:,10]+yaw)%360
        b[:,11]=np.where(b[:,11]>45,b[:,11]+tilt,-tilt)
        b[:,12]+=roll
        b[:,13:16]+=np.array([x,y,z])*.001
        b[:,3:7]=np.arctanh(np.clip(np.tanh(b[:,3:7])+finger,-.995,.995))
        out.append(b)
    return np.concatenate(out)
