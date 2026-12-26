"""Independent audit of all four discrete options, without any wrist residual."""
from lab import *
import csv
if __name__=='__main__':
    import evaluate as ev
    from ppo import obs
    from visual import t
    import torch
    t.set_num_threads(1)
    jobs=[(i,ev.SEED,k,j,[[0.,0.],[0.,0.]]) for k in range(9) for i in TEST for j in range(4)]
    prior=list(map(json.loads,open('test.jsonl')))
    assert len(prior)==576
    ev.warm(False)
    records=[]
    with mp.get_context('spawn').Pool(8,initializer=init) as pool,open('audit4.jsonl','w') as out,t.inference_mode():
        group=[]
        for ix,(r,images,_) in enumerate(pool.imap(episode,jobs)):
            if ix%4==0:
                z=images[0];group=[]
                feat=t.tensor(obs(z))
                plans=ev.candidates4()
                tic=time.perf_counter()
                pred=ev.base(t.cat((feat.expand(4,-1),plans.flatten(1)),1)).sigmoid()
                m=int((pred[:,0]-.6*pred[:,1]).argmax())
                ms=(time.perf_counter()-tic)*1000
            assert np.array_equal(z,images[0])
            group.append(r);print(json.dumps(r),file=out,flush=True)
            if ix%4==3:
                block=prior[ix//4*8:ix//4*8+8]
                for ref in [block[0],block[1],block[4]]:
                    b=group[ref['j']]
                    assert all(b[key]==ref[key] for key in ['passed','reason','rgb','max_overlap_mm','max_relative_slip_mm'])
                a=block[4]['j']
                records.append(dict(shape=r['shape'],case=r['case'],mask=''.join(str(int(v['passed'])) for v in group),coverage=int(any(v['passed'] for v in group)),MLP=m,JEPA=a,MLP_pass=int(group[m]['passed']),JEPA_pass=int(group[a]['passed']),MLP_over=int(group[m]['max_overlap_mm']>.5),JEPA_over=int(group[a]['max_overlap_mm']>.5),MLP_ms=ms))
                if len(records)%8==0:print('audit',len(records),flush=True)
    with open('audit4.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    print({k:sum(r[k] for r in records) for k in ['coverage','MLP_pass','JEPA_pass','MLP_over','JEPA_over']})
