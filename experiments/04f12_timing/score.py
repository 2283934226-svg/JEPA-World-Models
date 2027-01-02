"""Score each measurement before pooling. Bootstrap units are physical twin groups."""
import csv
from collections import defaultdict
from events import np,mode,cohort,delta,flip
def read(path):
    with open(path+'.csv') as f:return list(csv.DictReader(f))
def write(path,rows):
    with open(path+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
N=6400
seeds=[2701,2702,2703]
models=['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN','raw']
def load(k,s):return np.load(f'pred/{k}_{s}.npy',mmap_mode='r')
def run():
    db=dict(np.load('pool.npz'));D,T,main=cohort(db)
    i,j=np.where(main);neg=D[main].argmin(-1);pos=1-neg
    h=T[i,j,neg,1];assert (h>0).all()
    path=np.load('pred/paths.npy',mmap_mode='r')
    actual=delta(path[i,j,neg]);tau=flip(actual);delay=tau-h
    assert np.allclose(actual[:,-1],D[i,j,neg])
    Y=db['y'][:,1:4];L=path[...,0,:];V=db['velocity'][:,1:4,...,0]
    old=np.load('../04f9_probe/pool.npz')['first'][:3200,1:4,...,0];med=np.median(old[old>0])
    status=mode(V);hit=T>0
    print('pairs, unique, per limit, reversals, median delay, historical median T',len(i),len(set(i)),main.sum(0),(tau>0).sum(),np.median(delay[tau>0]),med)
    print('hits, classes',hit.sum(),np.bincount(status[hit]))
    counts=[]
    for k,level in enumerate([128,152,180]):
        counts.append(dict(limit_mm=level,opposite=((D[:,k].min(-1)<-.1)&(D[:,k].max(-1)>.1)).sum(),pairs=(j==k).sum(),hits=hit[:,k].sum(),**dict(zip(['back','quiet','forward'],np.bincount(status[:,k][hit[:,k]],minlength=3)))))
    write('counts',counts)
    cases=[dict(group=int(g+1),limit=int(db['limits'][l+1]),side='AB'[n],T_ms=t,tau_ms=u,delay_ms=u-t,delta_mm=d) for g,l,n,t,u,d in zip(i,j,neg,h,tau,actual[:,-1])]
    data=defaultdict(list)
    def add(z,m,key,a,mask=True,ids=None):
        a=np.asarray(a);mask=np.broadcast_to(mask,a.shape)
        def pool(b):
            b=b.reshape(len(a),-1).sum(1,dtype=float)
            if ids is not None:return np.bincount(ids,weights=b,minlength=N)
            assert len(b)==N
            return b
        data[z,m,key].append(np.stack([pool(np.where(mask,a,0)),pool(mask)]))
    def short(q,k):
        u=flip(actual,q)
        return (u>0)&(u>=h)&(u<=h+k)
    target=short(.1,10)
    add('neg','physics','within10',target,ids=i)
    add('neg','physics','flip',tau>0,ids=i)
    add('hit','physics','median_mae',abs(T-med),hit)
    add('hit','physics','quiet20',(abs(L[...,-1]-L[...,139])<=.1)&(status==1),hit)
    add('hit','physics','retreat',L.max(-1)-L[...,-1]>=.1,hit)
    for k,key in enumerate(['back','quiet','forward']):add('hit','physics',key,status==k,hit)
    def aligned(a):
        b=a[common]
        return b[np.arange(len(b))[:,None],h[common,None]-1+rel]
    rel=np.arange(-15,16);common=(h>15)&(h<=145)
    lines={'truth':aligned(actual)}
    print('fixed curve cohort',common.sum())
    for m in models:
        lines[m]=0
        for s in seeds:
            q=load('clock_'+m,s)
            gate,tm,st=[q[...,k].swapaxes(-1,-2) for k in range(3)]
            yes=gate>=0;err=abs(tm-T[...,None])
            for key,a,mask in [('time_mae',err,hit),('vs_median',err-abs(T-med)[...,None],hit),
                    ('joint5',yes&(err<=5),hit),('recall',yes,hit),('false_alarm',yes,~hit),
                    ('conditional5',err<=5,hit)]:
                add('hit',m,key,a,mask[...,None])
            for k,key in enumerate(['back','quiet','forward']):
                add('hit',m,key,st==k,(hit&(status==k))[...,None])
            def pair(key,a,mask=True):add('main',m,key,a,mask,i)
            c=load('curve_'+m,s);ix=np.arange(len(i))
            a=c[ix,neg];b=c[ix,pos];u=flip(a)
            lines[m]+=aligned(a.mean(1))/3
            pair('probe_flip',u>0);pair('probe_miss',(u==0),tau[:,None]>0)
            pair('probe_false',flip(b)>0)
            pair('probe_window',(u>=h[:,None])&(u<=h[:,None]+10))
            pair('probe_U',(a[...,-1]<-1e-7)&(b[...,-1]>1e-7))
            both=(u>0)&(tau[:,None]>0)
            if both.any():pair('probe_mae',abs(u-tau[:,None]),both)
            if m=='raw':continue
            p=load(m,s);d=delta(p[...,None])[...,0]
            dn=d[i,j,neg];dp=d[i,j,pos]
            wrong=dn>1e-7;right=dn< -1e-7
            pair('wrong',wrong);pair('right',right);pair('positive',dp>1e-7);pair('U',right&(dp>1e-7))
            pair('ties',~(wrong|right))
            add('all',m,'accuracy',(abs(d)>1e-7)&(d*D[...,None]>0),(abs(D)>1e-7)[...,None])
            add('all',m,'loss_mm',np.where(abs(d)<=1e-7,.5*abs(D[...,None]),np.where(d*D[...,None]<0,abs(D[...,None]),0.)))
            for label,ok in [('wrong',wrong),('right',right)]:
                for metric,k,v in [('within10',10,.1),('within5',5,.1),('within20',20,.1),('small',10,.01),('zero',10,0.)]:
                    add(label,m,metric,np.broadcast_to(short(v,k)[:,None],ok.shape),ok,i)
            pair('wrong_fast',wrong,target[:,None]);pair('wrong_slow',wrong,~target[:,None])
            for block,name in enumerate(['light','heavy']):
                e=np.diff(p[i,j,neg,...,block],axis=-1)[...,0]-np.diff(Y[i,j,neg,...,block],axis=-1)
                pair(name+'_bias',e);pair(name+'_mae',abs(e))
            for row,w,r in zip(cases,wrong,u):
                row[f'{m}_{s}_wrong_of8']=w.sum();row[f'{m}_{s}_flip_of8']=(r>0).sum()
    rows=[];arr=[]
    for (z,m,k),lst in data.items():
        assert len(lst)==(1 if m=='physics' else 3),(m,k,len(lst))
        v=np.stack(lst);num,den=v.mean(0)
        if not den.sum():
            print('undefined',z,m,k);continue
        row=dict(zone=z,model=m,metric=k,mean=num.sum()/den.sum(),den_total=round(v[:,1].sum()))
        for s,(x,y) in zip(seeds,np.broadcast_to(v,(3,2,N))):row[str(s)]=x.sum()/y.sum() if y.sum() else ''
        rows.append(row);arr.append([num,den])
    write('scores',rows);write('cases',cases)
    num,den=np.stack(arr,1)
    np.savez_compressed('clusters.npz',num=num,den=den)
    write('curves',[dict(ms=t,pairs=int(common.sum()),**{m:a[:,k].mean() for m,a in lines.items()}) for k,t in enumerate(rel)])
if __name__=='__main__':run()
