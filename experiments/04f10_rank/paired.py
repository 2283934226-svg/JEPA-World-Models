"""4F-10, all model outputs in [pair, world, draw] order. Positive rank = A above B."""
import csv,numpy as np
from pathlib import Path
from generate import publish
def write(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
models=['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN']
seeds=[2701,2702,2703]
methods=models+['raw','history','MLP_random','GRU_random']
db=dict(np.load('pool.npz'));n=6400
index=np.arange(n*6);group=index//6;level=db['limits'][1:4][index//2%3];force=4.5+.5*(index%2)
def align(x):return x[:,1:4,:,:,0].transpose(0,1,3,2).reshape(-1,2)
first=align(db['first']);hit=first>0
cap=level-db['origin'][group]
actual=cap[:,None]-align(db['y'])
diff=lambda a:a[:,0]-a[:,1]
gap=diff(actual);size=abs(gap)
sign=diff(hit.astype(int))
dis=sign!=0
valid=size>.10
full=np.ones(len(group),bool)
zones=dict(discordant=dis,all=full,dis_order=dis&valid,all_order=valid,free_order=valid&~hit.any(1),both_order=valid&hit.all(1))
for lim in [128,152,180]: zones[f'limit{lim}']=dis&(level==lim)
for f in [4.5,5.]: zones[f'force{f}']=dis&(force==f)
strata=dict(small=size<=1,mid=(size>1)&(size<=5),large=size>5)
for name,z in strata.items():zones[name]=dis&z
def ng(z):return np.unique(group[z]).size
cells={f'{l}_{a}_{t}':dis&(level==l)&(force==a)&z for l in [128,152,180] for a in [4.5,5.0] for t,z in strata.items()}
keep={k:z for k,z in cells.items() if ng(z)>=40}
def description():
    rows=[]
    for k,z in {**zones,**cells}.items():
        rows.append(dict(zone=k,pairs=z.sum(),groups=ng(z),ordered=(z&valid).sum(),hits=hit[z].sum(),
                  mean_gap_mm=size[z].mean() if z.any() else '',same_hit_order_error=(z&dis&(sign*gap>0)).sum(),
                  equal_weight=int(k in keep) if k in cells else ''))
    write('counts',rows)
    print('eligible cells',len(keep),'of 18, pairs',sum(z.sum() for z in keep.values()))
    assert len(keep)>0
def inputs(m,s):
    name='10NN_distance' if m=='10NN' else m
    arr=np.load(f'pred/out_{name}_{s}.npy',mmap_mode='r')
    def xy(x):return x.transpose(0,1,4,2,3).reshape(-1,2,8)
    raw=None
    if m in models:
        raw=cap[:,None,None]-xy(np.load(f'pred/{m}_{s}.npy',mmap_mode='r')[...,0])
    return xy(arr[...,0]),xy(arr[...,1]),raw
def win(x):return np.where(abs(x)<=1e-10,.5,x>0)
def metrics(m,s):
    scores,probe,raw=inputs(m,s)
    rank=win(diff(scores)*sign[:,None])
    positive=scores>=0
    both=(positive==hit[:,:,None]).all(1)
    item=dict(event_rank=rank,both_correct=both,rank_not_both=rank*~both,
              both_positive=positive.all(1),both_negative=~positive.any(1),
              accuracy=(positive==hit[:,:,None]).mean(1))
    for k,p in [('probe',probe),('native',raw)]:
        if p is None:continue
        e=p-actual[:,:,None]
        item[k+'_mae']=abs(e).mean(1)
        item[k+'_difference_mae']=abs(diff(e))
        item[k+'_mean_mae']=abs(e.mean(1))
        item[k+'_order']=win(diff(p)*np.sign(gap)[:,None])
        item[k+'_event_rank']=win(-diff(p)*sign[:,None])
        item[k+'_bias']=e.mean(1)
        np.testing.assert_allclose(item[k+'_mae'],np.maximum(abs(e.mean(1)),abs(diff(e))/2),atol=1e-10)
    result={k:v.mean(1) for k,v in item.items()}
    result['tpr_num']=(positive&hit[:,:,None]).sum(1).mean(1)
    result['tnr_num']=(~positive&~hit[:,:,None]).sum(1).mean(1)
    return result
def score():
    description();rows=[];data=[]
    for m in methods:
        series=[metrics(m,s) for s in seeds]
        if m==methods[0]:fields=list(series[0])
        X=np.array([[v.get(k,np.full(len(group),np.nan)) for k in fields] for v in series])
        data.append(X)
        arr=np.concatenate((X,X.mean(0,keepdims=True)))
        for key,z in {**zones,**cells,'equal':np.logical_or.reduce(list(keep.values()))}.items():
            if not z.any():continue
            mean=lambda v,mask: v[:,mask].mean(1)
            sub=[]
            for j,k in enumerate(fields[:-2]):
                mask=z
                if k.endswith('_order'):mask=z&valid
                if k in ['event_rank','both_correct','rank_not_both','both_positive','both_negative'] or k.endswith('_event_rank'):mask=z&dis
                if key=='equal':
                    parts=[mean(arr[:,j],mask&t) for t in keep.values() if (t&mask).any()]
                    val=np.mean(parts,0) if parts else np.full(4,np.nan)
                else:val=mean(arr[:,j],mask) if mask.any() else np.full(4,np.nan)
                sub.append(val)
            def ba(mask):
                h=hit[mask].sum();nh=(~hit[mask]).sum()
                if not h or not nh:return np.full(4,np.nan)
                return (arr[:,-2,mask].sum(1)/h+arr[:,-1,mask].sum(1)/nh)/2
            sub.append(np.mean([ba(t) for t in keep.values()],0) if key=='equal' else ba(z))
            for seed,v in zip([*seeds,'avg'],np.stack(sub,1)):
                row=dict(method=m,seed=seed,zone=key,pairs=z.sum(),groups=ng(z),**dict(zip(fields[:-2]+['BA'],v)))
                rows.append({k:('' if isinstance(x,float) and np.isnan(x) else x) for k,x in row.items()})
        print(m,flush=True)
    write('scores',rows);write('summary',[r for r in rows if r['seed']=='avg'])
    np.savez_compressed('paired.npz',fields=fields,methods=methods,seeds=seeds,values=np.array(data))
    publish('progress',dict(phase='stats',label='配对统计完成    /    可切换模型与种子',detail='接下来按孪生组进行 10,000 次配对重采样',pct=.95))
if __name__=='__main__':score()
