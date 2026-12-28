from decision import *
import csv
a=[x for x in map(json.loads,open('test.jsonl')) if x['mode']=='now']
assert len(a)==432
g=load_gates()
out=[]
for name,apply in g.items():
    rows=[x for x in a if x['name']==name]
    x=np.array([r['steps'][0] for r in rows])
    y=np.array([r['stable'] for r in rows])
    assert len(rows)==72
    motion=[0,1,2,13,14,15]
    forces=[3,4,5,6,7,8,10,11,16,17,18,19,20,21,23,24]
    with t.inference_mode():
        def score(z):
            net=apply.__self__;xx=t.tensor(z,dtype=t.float32)[:,None,:].expand(-1,2,-1)
            p=net(xx.repeat_interleave(5,dim=0),t.arange(5).repeat(len(z)),t.zeros(len(z)*5))[0].sigmoid().reshape(-1,5,3)
            util=.65*p[:,:,0]+.35*p[:,:,1]-.18*p[:,:,2]-.012*t.arange(5).clip(max=2)
            return p[:,0,0].numpy(),util.argmax(1).numpy()
        p0,a0=score(x)
        for mode,ids in [('intact',[]),('shuffle_motion',motion),('shuffle_forces',forces),('shuffle_contact',sorted(set(range(26))-set(motion)))]:
            rng=np.random.default_rng(271)
            for rep in range(20 if ids else 1):
                z=x.copy();z[:,ids]=x[rng.permutation(72)][:,ids]
                p,b=score(z);diff=p[y==1,None]-p[y==0]
                out.append(dict(name=name,mode=mode,run=rep,auc=float(((diff>0)+.5*(diff==0)).mean()),brier=float(((p-y)**2).mean()),changed=float((b!=a0).mean()),score_shift=float(abs(p-p0).mean())))
with open('sensitivity.csv','w') as f:
    w=csv.DictWriter(f,out[0]);w.writeheader();w.writerows(out)
for k in ['intact','shuffle_motion','shuffle_forces','shuffle_contact']:
 print(k,np.mean([[r['auc'],r['changed'],r['score_shift']] for r in out if r['mode']==k],axis=0))
