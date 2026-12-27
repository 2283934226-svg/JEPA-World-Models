from motion import *
import mujoco as mj
def check(ix,rotated=False):
    i=TEST[ix%8];c=scenes(i,271001 if ix<72 else 1612701,9)[ix%72//8]
    e=setup(i);e.prepare(c);tr=e.trial;m=tr.model;d=tr.data
    q=d.joint(tr.objects[i]+'_free');body=m.body(tr.objects[i]).id
    pos0=d.qpos[tr.qpos].copy()
    dims=np.array(no.ALL_ITEMS[i][2])
    if rotated:
        j=int(dims.argmin())
        if j!=2:
            q.qpos[2]=.035+dims[j]
            # local x -> world z via y rotation, local y via x
            q.qpos[3:]=np.array([1,j,1-j,0])/(2**.5)
    xy=[];angles=[];initial=q.qpos.copy()
    for k in range(1250):
        d.qpos[tr.qpos]=pos0;d.qvel[tr.dofs]=0
        mj.mj_step(m,d)
        for ct in d.contact:
            a,b=ct.geom
            assert not ((a in tr.hand and m.geom_bodyid[b]==body) or (b in tr.hand and m.geom_bodyid[a]==body))
        xy.append(float(np.linalg.norm(q.qpos[:2]-initial[:2])*1000))
        if k in [399,739,1249]:angles.append(float(2*np.rad2deg(np.arccos(min(1,abs(q.qpos[3:]@initial[3:]))))))
    return dict(ix=ix,shape=no.ALL_NAMES[i],pose='short_axis' if rotated else 'original',mass=c[4],mu=c[5],x0=initial[0],y0=initial[1],xy400=xy[399],xy740=xy[739],xy1250=xy[-1],max740=max(xy[:740]),max1250=max(xy),deg740=angles[1],deg1250=angles[2])
if __name__=='__main__':
    import csv
    lab.init()
    with open('original.csv' if os.getenv('ORIGINAL') else 'parked.csv','w') as f:
        for ix in range(144):
            if ix%8 not in (1,2,5,7):continue
            r=check(ix);r['pose']='original' if os.getenv('ORIGINAL') else 'stable'
            if ix==1:w=csv.DictWriter(f,r);w.writeheader()
            w.writerow(r)
