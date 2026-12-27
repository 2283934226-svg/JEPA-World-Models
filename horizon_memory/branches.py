from motion import *
SEED=932711
SITES=(1,2,5,7)
refs={r['ix']:r for r in map(json.loads,open('../filter_rank/closed_new.jsonl')) if r['mode']=='jepa_geo' and r['train_seed']==2701}
def branch(job):
    ix,opt=job
    i=TEST[ix%8];k=ix//8
    c=scenes(i,SEED,9)[k];e=setup(i);e.prepare(c)
    j=refs[ix]['j'] if ix%8!=5 else (8,12)[k%2]
    tic=2 if ix%8 in (5,7) else 7 # -240 ms / +160 ms
    def act(seq,options):
        return (opt if len(seq)==tic+1 else 0),np.zeros(2)
    r=run(e,c,j,[[0.,0.],[0.,0.]],early=act)
    sv=e.servo.early
    res=dict(ix=ix,j=j,option=opt,tic=tic,xy=c[1].tolist(),goal=c[2].tolist(),states=np.array(sv.states[:tic+1]).tolist() if not opt else [],prefix=None,
        pos=np.array(sv.pos[tic:]).tolist(),before=sv.before[tic] if len(sv.before)>tic else None,**{key:r.get(key) for key in ['shape','mass','mu','passed','reason','max_overlap_mm','max_relative_slip_mm','placement_error_mm']})
    import hashlib
    res['prefix']=hashlib.sha256(np.array(sv.states[:tic+1],dtype='<f8').tobytes()).hexdigest()
    return res
if __name__=='__main__':
    assert os.environ['CATALOG']=='new'
    jobs=[(ix,j) for ix in range(72) if ix%8 in SITES for j in range(len(pre.OPTIONS))]
    with mp.get_context('spawn').Pool(4,initializer=lab.init) as pool,open('branches.jsonl','w') as f:
        for n,r in enumerate(pool.imap(branch,jobs),1):
            print(json.dumps(r),file=f,flush=True)
            if n%15==0:print(n,r['shape'],flush=True)
