from rollout import *
plans=json.load(open('../stable_grasp/poses.json'))
def ref(t):
    i,k=t;p=plans[str(i)][1];c=scenes(i,G,9)[k];e=setup(i);e.prepare(c)
    r=run(e,c,p['j'],[[0.,0.],[0.,0.]],pose=p['a'])
    return dict(i=i,k=k,p=p['p'],ok=int(r['passed']),risk=int(r['reason']=='penetration limit'),reason=r['reason'])
if __name__=='__main__':
    with mp.get_context('spawn').Pool(4,initializer=lab.init) as pool,open('reference.jsonl','w') as f:
        for r in pool.imap(ref,[(i,k) for i in range(37,41) for k in range(9)]):print(json.dumps(r),file=f)
