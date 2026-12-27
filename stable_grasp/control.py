from models import *

SPLIT=os.environ.get('CATALOG','new')
RUNS=['fixed']+MODES
def init_models(sim=True):
    global plans,nets
    if sim:lab.init()
    nets=load_models()
    plans=json.load(open('poses.json'))
def control(ix,seed,mode,display=None):
    i=TEST[ix%8];pose=ix//144
    plan=plans[str(i)][pose];j=plan['j'];a=np.array(plan['a'])
    c=scenes(i,271001 if ix%144<72 else 1612701,9)[ix%72//8]
    e=setup(i) if display is None else display
    e.window=None;e.prepare(c)
    if display is not None:
        e.window=e;e.j=plan['p'];e.view.azimuth=a[10]+125
    early=None if mode=='fixed' else EarlyPolicy(nets[mode,seed])
    r=run(e,c,j,[[0.,0.],[0.,0.]],title=mode if display is not None else None,early=early,pose=a)
    assert r['actual_mu'] is None or abs(r['actual_mu']-c[-1])<1e-6
    sv=e.servo;early=sv.early;arr=early.arrays()
    row={k:r.get(k) for k in ['passed','reason','max_overlap_mm','max_relative_slip_mm','placement_error_mm','airborne_ms','opposed_ms','supporting_hand_ms','longest_contact_gap_ms','external_support_ms','shape','mass','mu']}
    row.update(pose=pose,p=plan["p"],ix=ix,train_seed=seed,mode=mode,j=j,sim=e.trial.data.time,first=sv.first,trace=early.info,ms=early.times,close0=early.close0,close_ms=sv.times)
    row.update(over_phase=e.trial.probe_phase if r['reason']=='penetration limit' else None)
    if r['reason']=='penetration limit':
        tr=e.trial;m=tr.model;owner=m.geom_bodyid
        def relevant(u,v):return owner[u]==owner[tr.object] or (u in tr.hand and v in tr.obstacles)
        ct=min((c for c in tr.data.contact if relevant(*c.geom) or relevant(*c.geom[::-1])),key=lambda c:c.dist)
        row['collision']=sorted(['object' if owner[g]==owner[tr.object] else 'hand' if g in tr.hand else m.geom(g).name for g in ct.geom])
    row.update(forecasts=early.policy.pred if early.policy else [])
    if arr is not None and mode=='fixed':
        x,u,f,y=arr
        row['observed']=np.vstack([x,f[-1]]).tolist()
    return row
def job(args):return control(*args)
if __name__=='__main__':
    jobs=[(ix,s,arm) for b in range(144) if b%8 in (1,2,5,7) for ix in [144+b,b] for arm in RUNS for s in (SEEDS if arm!="fixed" else SEEDS[:1])]
    path=Path('closed_'+SPLIT+'.jsonl')
    k=len(path.read_text().splitlines()) if path.exists() else 0
    with mp.get_context('spawn').Pool(11,initializer=init_models) as pool,path.open('a') as f:
        for idx,r in enumerate(pool.imap(job,jobs[k:]),1+k):
            print(json.dumps(r,default=float),file=f,flush=True)
            if idx%14==0:status(f'{SPLIT} | MLP vs JEPA + fixed | {idx}/{len(jobs)} | 3 seeds | Q close')
