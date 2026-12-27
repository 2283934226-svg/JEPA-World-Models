from models import *
import closing
SPLIT=os.environ.get('CATALOG','new')
MODES=['fixed','mlp','jepa','mlp_full','jepa_full']
def init_models(sim=True):
    global plans,nets,late
    if sim:lab.init()
    nets=load_models();late=closing.load_models()
    plans={(x['ix'],x['train_seed']):x for x in map(json.loads,open('../filter_rank/closed_'+SPLIT+'.jsonl')) if x['mode']=='jepa_geo'}
    assert len(plans)==216
def control(ix,seed,mode,display=None):
    ref=plans[ix,seed];i=ref['obj'];j=ref['j'];a=expand.menu(i)[j]
    assert np.array_equal(a,ref['a'])
    c=scenes(i,ref['seed'],9)[ref['case']]
    e=setup(i) if display is None else display
    e.window=None;e.prepare(c)
    e.replan=lambda phase:setattr(e,'commands',ref['plans'][min(phase,len(ref['plans'])-1)])
    if display is not None:
        e.window=e;e.j=j;e.view.azimuth=a[10]+125
    key=(mode.split('_')[0],seed)
    pol=closing.Policy(late[key]) if mode.endswith('_full') else None
    early=None if mode=='fixed' else EarlyPolicy(nets[key])
    r=run(e,c,j,ref['plans'][0],pol,title=mode if display is not None else None,early=early)
    if mode=='fixed':
        assert all(r[key]==ref[key] for key in ['reason','max_overlap_mm','max_relative_slip_mm']), (ix,seed,r['reason'],ref['reason'])
    sv=e.servo;early=sv.early;arr=early.arrays()
    row={k:r.get(k) for k in ['passed','reason','max_overlap_mm','max_relative_slip_mm','placement_error_mm','airborne_ms','shape','mass','mu']}
    row.update(ix=ix,train_seed=seed,mode=mode,j=j,sim=e.trial.data.time,first=sv.first,trace=early.info,ms=early.times,close0=early.close0,close_ms=sv.times)
    row.update(over_phase=e.trial.probe_phase if r['reason']=='penetration limit' else None)
    if r['reason']=='penetration limit':
        tr=e.trial;m=tr.model;owner=m.geom_bodyid
        def relevant(u,v):return owner[u]==owner[tr.object] or (u in tr.hand and v in tr.obstacles)
        ct=min((c for c in tr.data.contact if relevant(*c.geom) or relevant(*c.geom[::-1])),key=lambda c:c.dist)
        row['collision']=sorted(['object' if owner[g]==owner[tr.object] else 'hand' if g in tr.hand else m.geom(g).name for g in ct.geom])
    if arr is not None:
        x,u,_,y=arr
        row['displacement']=np.linalg.norm(np.array(early.pos)[:,:2],axis=1).tolist()
        if mode=='fixed':
            with t.inference_mode():
                preds={n:nets[n,seed](t.tensor(x,dtype=t.float32),t.tensor(u,dtype=t.float32))[0].numpy() for n in ['mlp','jepa']}
            preds.update(still=np.zeros_like(y),velocity=x[:,3:5]*5)
            row['audit']={n:np.linalg.norm(p-y,axis=1).tolist() for n,p in preds.items()}
            row['pre']=early.before[:len(y)]
            row['moved']=np.linalg.norm(y,axis=1).tolist()
    return row
def job(args):return control(*args)
if __name__=='__main__':
    jobs=[(ix,s,arm) for ix in range(72) for s in SEEDS for arm in MODES]
    with mp.get_context('spawn').Pool(13,initializer=init_models) as pool,open('closed_'+SPLIT+'.jsonl','w') as f:
        for idx,r in enumerate(pool.imap(job,jobs),1):
            print(json.dumps(r,default=float),file=f,flush=True)
            if idx%12==0:status(f'{SPLIT} | pre-contact | MLP vs JEPA | {idx}/{len(jobs)} | 3 seeds | Q close')
