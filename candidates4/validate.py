from pathlib import Path
root=Path(__file__).resolve().parent
exec((root/'run.py').read_text().split('g.lab.init()')[0])
# fixed set, hold all 9 mass x friction combinations per size
g.lab.init()
try:
 for n in range(int(sys.argv[1]),72,12):
    i=33+n//9;k=n%9
    j=[3,19][n%2]
    dest=root/'validation'/f'{n:03}.json'
    if dest.exists():continue
    rng=np.random.default_rng(872340+n)
    c=(i,rng.uniform(-.0055,.0055,2),rng.uniform([-.016,.095],[.056,.145]),62,[55,95,125][k%3],[.5,.85,1.1][k//3])
    rollout.scenes=lambda *_:[c]
    e=g.lab.setup(i);rows=[]
    for a in list(range(6))+['swapRoll','inward','cross','rotate']:
        if isinstance(a,int):v=Branch(e,a);pose=j;shift=None
        else:
            config=actions[a];v=Test(e,config);new,shift=config[-2:]
            pose=22-j if new=='swap' else new
        e.trial.gate=v
        orig=rollout.A[pose].copy()
        if shift:rollout.A[pose,13:16]+=np.array(shift)*.001
        r,x=g.episode((i,0,pose),None)
        rollout.A[pose]=orig
        rows.append(dict(a=a,pose=pose,state=v.digest,**{z:r[z] for z in ('ok','reason','slip','peak','error','time','peakN','risk','phase')}))
    assert rows[0]['state'] and len(set(r['state'] for r in rows[:6]))==1
    dest.write_text(json.dumps(dict(id=n,obj=g.no.ALL_NAMES[i],pose=j,scene=c,rows=rows),default=lambda x:x.tolist()))
    print(n)
finally:g.lab.env.camera.close()
