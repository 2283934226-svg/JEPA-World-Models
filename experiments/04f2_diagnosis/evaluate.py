"""After every prediction file exists, compute paired estimates on old dev only."""
from common import *
import csv

def save(file,rows):
    with open(file,'w') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def measure(pred):
    y=pred.astype(float)
    sep=np.abs(y[...,0]-y[...,1])
    top=np.where(sep==sep.max(-1,keepdims=True),F[:,None,None,None,:],np.inf).min(-1)
    j=np.argmax(top[...,None]==F[:,None,None,None,:],-1)
    loss=lambda k: R[np.arange(n)[:,None,None],np.arange(2)[None,:,None],k]
    h,p,m,b=[loss(j[...,i]) for i in range(4)]
    q=j[...,1]
    sw=loss(q[:,::-1])
    wait=loss(j[:,::-1,:,0])
    assert np.array_equal(j[:,0,:,2:],j[:,1,:,2:])
    rnd=np.roll(q,1,axis=2)
    assert abs((loss(rnd)-p).mean())<1e-10
    scores=dict(H=h,P=p,M=m,N=b,G=h-p,masked_gain=m-p,U=sw-p,U_hold=wait-h,
                probe_specific=sw-p-wait+h,swap_rate=q[:,::-1]!=q,noise_rate=q!=rnd,
                hit=p<1e-8,gap_mae=abs(sep[...,1,:]-gap[:,:,None]).mean(-1),
                endpoint_mae=abs(y[...,1,:,:]-end[:,:,None]).mean((-1,-2)),
                score_shift=abs(sep[...,1,:]-sep[:,::-1,:,1,:]).mean(-1))
    return {k:v.mean((1,2)) for k,v in scores.items()}

if __name__=='__main__':
    assert Path('probe.csv').exists() and len(list(Path('pred').glob('*.npy')))==33
    end=truth('dev')[:,:,:,-1]
    gap=abs(end[...,0]-end[...,1])
    n=len(gap)
    assert n==200
    F=data('dev')['f']
    R=gap.max(-1,keepdims=True)-gap
    table={};seeds=[];summary=[];diffs=[]
    W=np.random.default_rng(42230).multinomial(n,np.full(n,1/n),10000)/n
    def interval(a):
        return np.percentile(W@a.mean(0),[2.5,97.5])
    def compare(m,contrast,a):
        l,h=interval(a)
        diffs.append(dict(model=m,contrast=contrast,mean=a.mean(),lo=l,hi=h,**dict(zip(map(str,SEEDS),a.mean(1)))))
    for m in (*MODELS,'10NN'):
        for arm in (('raw','std','legacy') if m=='10NN' else ('raw','std')):
            results=[]
            for s in SEEDS:
                row=measure(np.load(f'pred/{m}_{arm}_{s}.npy'))
                seeds.append(dict(model=m,arm=arm,seed=s,**{k:v.mean() for k,v in row.items()}))
                results.append(row)
            u={k:np.stack([r[k] for r in results]) for k in row}
            table[m,arm]=u
            l,h=interval(u['U'])
            summary.append(dict(model=m,arm=arm,**{k:v.mean() for k,v in u.items()},U_low=l,U_high=h))
            compare(m,arm+'_U',u['U'])
            compare(m,arm+'_U_minus_hold',u['probe_specific'])
        a,b=table[m,'raw'],table[m,'std']
        compare(m,'D',b['U']-a['U'])
        compare(m,'P_improvement',a['P']-b['P'])
        compare(m,'G_change',b['G']-a['G'])
    for m in ('MLP','GRU'):
        for arm in ('raw','std'):
            base,aux=table[m,arm],table[m+'-JEPA',arm]
            compare(m,arm+'_JEPA_added_U',aux['U']-base['U'])
            compare(m,arm+'_JEPA_P_improvement',base['P']-aux['P'])
    save('seeds.csv',seeds)
    save('summary.csv',summary)
    save('effects.csv',diffs)
    np.savez_compressed('paired.npz',**{f'{m}_{a}_{k}':val for (m,a),v in table.items() for k,val in v.items()})
    for r in summary:
        print(r['model'],r['arm'],*[round(r[k],4) for k in ['H','P','U','U_hold','swap_rate','noise_rate','G','gap_mae']])
