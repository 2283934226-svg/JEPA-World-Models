from models import *
from analysis import read,save,curved
@t.inference_mode()
def evaluate(nets,split):
    data=read('closed_'+split)
    assert len(data)==(486 if split=='stable' else 972 if split=='repeat' else 1944)
    scores=[]
    for seed in SEEDS:
        xs=[];hs=[];truth=[];meta=[]
        for r in data:
            if r['mode']!='fixed' or r['train_seed']!=seed or 'observed' not in r:continue
            seq=np.array(r['observed'])
            for k,step in enumerate(r['trace']):
                if not step[3] or k+1>=len(seq):continue
                xs.append(seq[k]);hs.append(history(seq[:k+1]))
                truth.append([10*(seq[k+h,:2]-seq[k,:2]) if k+h<len(seq) else [np.nan,np.nan] for h in HORIZONS])
                meta.append((r['ix'],r['shape'],k,curved(r)))
        x=t.tensor(np.array(xs),dtype=t.float32);h=t.tensor(np.array(hs));y=np.array(truth)
        for name in ['still','velocity']+MODES:
            if name=='still':pred=np.zeros_like(y)
            elif name=='velocity':pred=x[:,None,3:5].numpy()*10*np.array(HORIZONS)[None,:,None]
            else:pred=nets[name,seed](x,h,t.zeros(len(x),8,5))[0].numpy()
            for j in range(pred.shape[1]):
                err=np.linalg.norm(y[:,j]-pred[:,j],axis=1)
                for group in ['all','curved']:
                    mask=np.isfinite(err)&np.array([group=='all' or v[3] for v in meta])
                    moving=mask&(np.linalg.norm(y[:,j],axis=1)>.5)
                    scores.append(dict(split=split,seed=seed,group=group,mode=name,horizon=80*HORIZONS[j],N=int(mask.sum()),total=float(err[mask].sum()),mae=float(err[mask].mean()),moving=int(moving.sum()),moving_total=float(err[moving].sum()),moving_mae=float(err[moving].mean()) if moving.any() else ''))
    return scores
@t.inference_mode()
def branch_eval(nets):
    data=read('branches')
    assert len(data)==540
    out=[];sites=[]
    for ix in sorted(set(r['ix'] for r in data)):
        a=[r for r in data if r['ix']==ix]
        assert len({r['prefix'] for r in a})==1 and [r['option'] for r in a]==list(range(15))
        assert len({str(r['xy']) for r in a})==1 and len({r['before'] for r in a})==1
        r=a[0];seq=np.array(r['states'])
        y=np.array([q['passed'] for q in a],bool)
        sites.append(dict(ix=ix,shape=r['shape'],before=r['before'],N=len(a),wins=int(y.sum()),no_change=int(y[0]),mixed=int(y.any() and not y.all()),over=sum(q['reason']=='penetration limit' for q in a)))
        if r['before'] is None:continue
        for seed in SEEDS:
            for name in MODES:
                net=nets[name,seed];policy=EarlyPolicy(net)
                j,_=policy(seq,pre.OPTIONS)
                u=t.zeros(15,8,5);u[:,0]=t.tensor(pre.OPTIONS,dtype=t.float32)
                pred=net(t.tensor(seq[-1],dtype=t.float32).expand(15,-1),t.tensor(history(seq)).expand(15,-1),u)[0].numpy()
                val=np.linalg.norm(seq[-1,:2]*10+pred,axis=2)+.4*np.linalg.norm(pred,axis=2)
                cost=np.average(val,axis=1,weights=[1,.6,.4,.25][:pred.shape[1]])+.053*(pre.OPTIONS**2).sum(1)
                auc=''
                if y.any() and not y.all():
                    delta=cost[y][:,None]-cost[~y]
                    auc=float(np.mean((delta<0)+.5*(delta==0)))
                out.append(dict(ix=ix,shape=r['shape'],seed=seed,mode=name,option=j,win=int(y[j]),still=int(y[0]),best=int(y.any()),auc=auc,top3=int(y[cost.argsort()[:3]].any())))
    save('sites',sites);save('branch_scores',out)
if __name__=='__main__':
    import sys
    nets=load_models()
    if 'branches' in sys.argv:branch_eval(nets)
    for s in ['new','old','repeat','stable']:
        if s in sys.argv:save('forecast_'+s,evaluate(nets,s))
