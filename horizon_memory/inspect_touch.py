from motion import *
import mujoco as mj,csv
from analysis import read,save
def audit(e,spec,row):
    ix=spec['ix'];i=spec['obj'];j=spec['j'];tr=e.trial;d=tr.data;m=tr.model
    c=scenes(i,spec['seed'],9)[spec['case']]
    e.prepare(c);e.replan=lambda ph:setattr(e,'commands',spec['plans'][min(ph,len(spec['plans'])-1)])
    def policy(seq,u):
        target=row['trace'][len(seq)-1][4:9]
        ix=np.argmin(np.linalg.norm(u+seq[-1][12:17]-target,axis=1))
        assert np.allclose(u[ix]+seq[-1][12:17],target)
        return ix,np.zeros(2)
    original=mj.mj_step;trace=[]
    def step(model,data):
        original(model,data)
        obj=tr.object;bid=m.geom_bodyid[obj]
        force=0.;peak=0.;contact='';dist=100;lev=0.;buff=np.zeros(6)
        for l,p in enumerate(d.contact):
            u,v=p.geom
            if m.geom_bodyid[v]==bid:u,v=v,u
            if m.geom_bodyid[u]!=bid:continue
            if v in tr.hand:
                dist=min(dist,p.dist*1000)
                if p.efc_address<0:continue
                mj.mj_contactForce(m,d,l,buff)
                force+=buff[0]
                if buff[0]>peak:peak=buff[0];contact=tr.hand[v]
            elif p.efc_address>=0:
                mj.mj_contactForce(m,d,l,buff);lev+=buff[0]
        q=d.joint(tr.objects[i]+'_free')
        trace.append([len(trace)+1,force,peak,contact,dist if dist!=100 else None,lev,np.linalg.norm(q.qpos[:2]-c[1])*1000,q.qpos[2]*1000,np.linalg.norm(q.qvel[:2])*1000])
    mj.mj_step=step
    try:r=run(e,c,j,spec['plans'][0],early=policy)
    finally:mj.mj_step=original
    assert all(r[k]==row[k] for k in ('reason','max_overlap_mm','max_relative_slip_mm'))
    # Control: same initial object and gravity, hand parked clear of the scene.
    e.prepare(c);pos0=d.qpos[tr.qpos].copy()
    clear=[];other=0
    for k in range(len(trace)):
        d.qpos[tr.qpos]=pos0;d.qvel[tr.dofs]=0
        original(m,d)
        for ct in d.contact:
            a,b=ct.geom
            assert not ((a in tr.hand and b==tr.object) or (b in tr.hand and a==tr.object))
        q=d.joint(tr.objects[i]+'_free')
        clear.append(np.linalg.norm(q.qpos[:2]-c[1])*1000)
    def first(p):return next((x[0] for x in trace if p(x)),None)
    hit=first(lambda x:x[1]>1e-8);shown=first(lambda x:x[2]>=.035)
    drift=first(lambda x:x[6]>=1)
    instants=[x[0] for x in trace if x[2]>=.035]
    prefix=trace[:(hit-1 if hit else len(trace))]
    gap=next((k for k in range(1,len(instants)) if instants[k]!=instants[k-1]+1),len(instants))
    key=f"{ix}_{row['train_seed']}_{row['mode']}"
    with open('touch/'+key+'.csv','w') as f:
        w=csv.writer(f);w.writerow(['ms','hand_N','peak_N','link','gap_mm','other_N','xy_mm','z_mm','speed_mm_s','parked_xy_mm'])
        for t,v in zip(trace,clear):w.writerow(t+[v])
    return dict(key=key,shape=r['shape'],reason=r['reason'],hit=hit,marker=shown,first_burst_ms=gap,drift1=drift,max_pre_mm=max([0]+[x[6] for x in prefix]),max_xy_mm=max(x[6] for x in trace),parked_mm=max(clear),peak_N=max(x[2] for x in trace),peak_speed=max(x[8] for x in trace),contact_ms=len(instants))
if __name__=='__main__':
    assert os.environ['CATALOG']=='new';Path('touch').mkdir(exist_ok=True)
    lab.init();refs={(r['ix'],r['train_seed']):r for r in read('../filter_rank/closed_new') if r['mode']=='jepa_geo'}
    data={(r['ix'],r['train_seed'],r['mode']):r for r in read('closed_new')}
    out=[]
    for i,s,modes in json.load(open('new_picks.json')):
        for mode in modes:
            r=audit(setup(TEST[i%8]),refs[i,s],data[i,s,mode])
            out.append(r);print(r,flush=True);save('contact_check',out)
