"""Paired scoring of recorded real MuJoCo trials. No extra physics attributed to counterfactual rankings."""
from evaluate import *
import csv,itertools,collections
import evaluate as ev
def save(path,rows):
    with open(path+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def check(split):
    raw=list(map(json.loads,open(split+'.jsonl')))
    imgs=np.load(split+'.npy')
    assert len(raw)==288 and len(imgs)==72
    for i in range(72):
        r=raw[i*4:i*4+4]
        assert len(set(tuple(a['a']) for a in r))==4
        assert all(a['j']==j and (a['obj'],a['case'])==(TEST[i%8],i//8) and a['rgb']==r[0]['rgb'] for j,a in enumerate(r))
    return raw,imgs
def score(x,y):
    data=t.tensor(np.stack([np.r_[cv2.resize(z,(16,12),interpolation=cv2.INTER_AREA).flatten(),cv2.resize(g,(16,12),interpolation=cv2.INTER_AREA).flatten()] for z,g in zip(x,y)])).float()/127.5-1
    plans=candidates4()[None].expand(len(x),-1,-1,-1)
    h=ev.base(t.cat([data[:,None].expand(-1,4,-1),plans.flatten(2)],2)).sigmoid()
    scores={'MLP':h[:,:,0]-.6*h[:,:,1],'PPO':ev.ac(data)[:,:4]}
    info={k:pixels(v)[:,None,None].expand(-1,4,-1,-1,-1,-1) for k,v in [('pixels',x),('goal',y)]}
    scores['JEPA']=-ev.wm.get_cost(info,plans)
    assert all(t.isfinite(q).all() for q in scores.values())
    return {k:v.numpy() for k,v in scores.items()}
@t.inference_mode()
def audit(split):
    raw,imgs=check(split)
    targets=np.stack([goal(x) for x in imgs])
    blank=np.full_like(imgs,128)
    sh=[donor(i) for i in range(72)]
    assert sorted(sh)==list(range(72)) and all(i%8!=j%8 for i,j in enumerate(sh))
    groups={'normal':(imgs,targets),'blank':(blank,blank),'shuffle':(imgs[sh],targets[sh]),'shuffle_obs':(imgs[sh],targets),'shuffle_goal':(imgs,targets[sh]),'mask_obs':(blank,targets),'mask_goal':(imgs,blank)}
    perms=list(itertools.permutations(range(4)))
    out=[];stats=[];permcheck=[]
    for seed in SEEDS:
        select_model(seed)
        for mode,(x,y) in groups.items():
            scores=score(x,y)
            if mode=='normal':ref=scores
            for name,m in scores.items():
                selected=m.argmax(1)
                for ix,j in enumerate(selected):
                    rec=raw[ix*4+j]
                    gap=np.sort(m[ix])[-1]-np.sort(m[ix])[-2]
                    out.append(dict(split=split,seed=seed,method=name,mode=mode,ix=ix,shape=rec['shape'],j=j,passed=int(rec['passed']),overlap=int(rec['max_overlap_mm']>.5),changed=int(j!=ref[name][ix].argmax()),donor=sh[ix],margin=gap,scores=' '.join(map(str,m[ix]))))
                    if mode=='normal':
                        assert gap>0
                        for p in perms:
                            # Whole candidate retains its code vs changing which grasp each code executes.
                            physical=p[m[ix,list(p)].argmax()]
                            assert physical==j
                            permcheck.append(dict(split=split,seed=seed,method=name,ix=ix,permutation=''.join(map(str,p)),stable=physical,remapped=p[j],stable_pass=int(rec['passed']),remap_pass=int(raw[ix*4+p[j]]['passed'])))
                block=out[-72:]
                stats.append(dict(split=split,seed=seed,method=name,mode=mode,success=sum(r['passed'] for r in block),overlap=sum(r['overlap'] for r in block),changed=sum(r['changed'] for r in block),P0=int((selected==0).sum()),P1=int((selected==1).sum()),P2=int((selected==2).sum()),P3=int((selected==3).sum())))
    save('scores_'+split,out);save('static_'+split,stats);save('permutations_'+split,permcheck)
    print(split,'NN, Fixed, Any, Random expected',sum(r['passed'] for r in raw if r['nn']==r['j']),sum(r['passed'] for r in raw[::4]),sum(any(z['passed'] for z in raw[i:i+4]) for i in range(0,288,4)),sum(r['passed'] for r in raw)/4)
    for method in ['JEPA','MLP','PPO']:
        for mode in groups:
            g=[r for r in stats if r['method']==method and r['mode']==mode]
            print(method,mode,[(r['success'],r['changed']) for r in g])
if __name__=='__main__':
    init_eval(False)
    for split in ['old','new']:audit(split)
