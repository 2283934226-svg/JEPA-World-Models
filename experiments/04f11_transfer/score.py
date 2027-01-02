"""Rows are matched world pairs; reduce draws after checking decisions for each draw."""
import numpy as np,csv
from generate import publish
def write(path,rows):
    with open(path+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def read(path):
    with open(path+'.csv') as f:return list(csv.DictReader(f))
models=['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN']
seeds=[2701,2702,2703];eps=1e-7
db=dict(np.load('pool.npz'));n=len(db['x']);N=n*3
y=db['y'][:,1:4].reshape(N,2,1,2,2)
cap=(db['limits'][None,1:4]-db['origin'][:,None]).reshape(N,1,1,1,1)
def margin(x):
    g=abs(x[...,0]-x[...,1])
    return g[...,1]-g[...,0]
truth=margin(y)
hit=db['first'][:,1:4,:,1,0].reshape(N,2,1)>0
one=hit.sum(1)[:,0]==1
def opposite(t):return (truth.min(1)[:,0]<-t)&(truth.max(1)[:,0]>t)
main=one&opposite(.1)
zones=dict(main=main,opposite=opposite(.1),loose=one&opposite(eps),strict=one&opposite(.5),
           loose_opposite=opposite(eps),strict_opposite=opposite(.5),all=np.ones(N,bool))
for j,l in enumerate([128,152,180]):zones[str(l)]=main&(np.arange(N)%3==j)
def load(m,s,k=''):
    return np.load(f'pred/{k}{m}_{s}.npy',mmap_mode='r').reshape(N,2,8,2,-1)
def action(d):
    # U, V and R valid only on subsets with opposite best choices.
    i=truth[:,0]>0
    p=np.where(i,d[:,0],d[:,1]);q=np.where(i,d[:,1],d[:,0])
    R=p-q>eps;U=(p>eps)&(q<-eps);V=(p<-eps)&(q>eps)
    big=(p>eps)&(q>eps);small=(p<-eps)&(q<-eps)
    tie=~(U|V|big|small)
    assert (R|~U).all()
    acc=np.where((abs(d)<=eps)|(truth==0),.5,(d>0)==(truth>0))
    return dict(R=R,U=U,V=V,same=big|small,big=big,small=small,tie=tie,
                upper=p-q>2*eps,R_no_U=R&~U,accuracy=acc,loss=(1-acc)*abs(truth))
def native(m,s):
    x=load(m,s);a=action(margin(x))
    z=load(m,s,'out_')[...,1,0]
    high=np.where(hit[:,0],z[:,0],z[:,1]);low=np.where(hit[:,0],z[:,1],z[:,0])
    hr=high-low>1e-10;hu=(high>=0)&(low<0)
    a.update(hit_R=hr,hit_U=hu,gap=hr.astype(float)-a['R'],hitR_no_R=hr&~a['R'],
             hitU_no_R=hu&~a['R'],hitR_and_U=hr&a['U'],mae=abs(x[...,0]-y[...,0]))
    return x,a
def run():
    counts=[dict(zone=k,pairs=int(z.sum()),groups=int(z.reshape(n,3).any(1).sum())) for k,z in zones.items()]
    write('counts',counts);print(counts,flush=True)
    assert main.sum()>0
    data={};base={}
    def add(k,v):
        assert len(v)==N and np.isfinite(v).all()
        data.setdefault(k,[]).append(v.reshape(N,-1).mean(1))
    def collect(m,variant,d):
        for metric,v in d.items():
            if variant in ('raw','offset') or metric in ('R','U','loss','mae'):
                add((m,variant,metric),v)
    for s in seeds:
        for m in models:
            x,a=native(m,s);base[m]=a
            collect(m,'raw',a)
            b=margin(np.load(f'pred/ref_{m}_{s}.npy')).reshape(N,1,1)
            adj=action(margin(x)-b)
            assert np.array_equal(a['R'],adj['R'])
            collect(m,'offset',adj)
            for k in ('U','loss'):add((m,'offset_minus_raw',k),adj[k].astype(float)-a[k])
            add((m,'offset','fixed'),adj['U']&~a['U']);add((m,'offset','broken'),a['U']&~adj['U'])
            # Endpoint swaps, preserving the other prediction, including its sign.
            u=action(margin(np.where([True,False],y,x)))
            v=action(margin(np.where([False,True],y,x)))
            collect(m,'true_light',u);collect(m,'true_heavy',v)
            oracle=action(margin(np.broadcast_to(y,x.shape)))
            assert oracle['U'][main].all() and oracle['loss'].max()<=eps
            collect(m,'true_both',oracle)
            for k in ('U','R','loss'):add((m,'light_minus_heavy',k),u[k].astype(float)-v[k])
            if m=='10NN':continue
            for extra in (0,1):
                xy=load(m,s,f'axes{extra}_')
                left=xy[...,:2];right=xy[...,2:]
                np.testing.assert_allclose(margin(left),margin(right),atol=1e-7,rtol=0)
                for r,label in [(left,'remain'),(right,'move')]:
                    d=action(margin(r));d.update(mae=abs(r[...,0]-(cap-y)[...,0]))
                    collect(m,label+str(extra),d)
                    if label=='remain':prev=d
                    else:add((m,'move_minus_remain'+str(extra),'mae'),d['mae']-prev['mae'])
                if not extra:direct=prev
                else:add((m,'with_c_minus_without','mae'),prev['mae']-direct['mae'])
        for m in models[:4]:
            nn=base['10NN'];a=base[m];U=a['U'];W=nn['U']
            d=dict(both=U&W,net_only=U&~W,nn_only=W&~U,neither=~(U|W),
                   loss=np.minimum(a['loss'],nn['loss']))
            for k,v in d.items():add((m,'overlap',k),v)
            for label,own,other in [('net',a,nn),('nn',nn,a)]:
                failed=~other['U']
                add((m,label+'_when_other_fails','den'),failed)
                for k,v in [('U',own['U']),('V',own['V']),('excess',own['U'].astype(float)-own['V'])]:
                    add((m,label+'_when_other_fails',k),v*failed)
        for m in ['MLP','GRU']:
            for k in ['R','U','hit_R','hit_U','loss','gap']:
                add((m,'jepa_minus_base',k),base[m+'-JEPA'][k].astype(float)-base[m][k])
        print(s,'complete',flush=True)
    keys=list(data)
    # Compact archive for rerunning group inference. Exclude invalid pairs from event/decision data.
    specs=[];nums=[];denoms=[];table=[]
    for (m,v,k),arr in data.items():
        if k=='den':continue
        conditional=v.endswith('fails')
        a=np.asarray(arr);assert a.shape==(3,N)
        if k in ('mae','accuracy','loss'):names=['all','main']
        elif v=='raw':names=[q for q in zones if q!='all' and ('opposite' not in q or k not in ('hit_R','hit_U','gap','hitR_no_R','hitU_no_R','hitR_and_U'))]
        else:names=['main']
        for name in names:
            z=zones[name]
            den=np.asarray(data[m,v,'den']) if conditional else np.ones_like(a)
            num=a*z;den=den*z
            vals=num.sum(1)/den.sum(1)
            avg=num.sum()/den.sum()
            info=dict(zone=name,model=m,variant=v,metric=k)
            specs.append(info);nums.append(num.mean(0).reshape(n,3).sum(1))
            denoms.append(den.mean(0).reshape(n,3).sum(1))
            table.append(dict(**info,mean=avg,**{str(s):t for s,t in zip(seeds,vals)}))
    write('scores',table)
    np.savez_compressed('clusters.npz',num=np.array(nums),den=np.array(denoms))
    # Pair-level archive of the primary metrics and predictions of the selected examples.
    ids=np.flatnonzero(main)
    rows=[]
    for i in ids:
        r=dict(group0=i//3,limit=[128,152,180][i%3],delta_A=truth[i,0,0],delta_B=truth[i,1,0],hit_A=int(hit[i,0,0]))
        for m in models:
            for k in ['hit_R','R','U','V','same']:r[m+'_'+k]=np.mean([arr[i] for arr in data[m,'raw',k]])
        rows.append(r)
    write('cases',rows)
    publish('progress',dict(phase='stats',label=f'主集 {len(ids):,} 对    /    核验配对区间',detail='按孪生组联合重采样 10,000 次，三个种子共享分组',pct=.93))
if __name__=='__main__':run()
