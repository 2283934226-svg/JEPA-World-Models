import csv
from generate import *
def write(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    d=dict(np.load('pool.npz'))
    L=classify(d['y'],d['active'])[:,1:]
    K=d['active'][:,1:].sum(-1)
    R=L%2;C=K>0
    assert np.array_equal(L,C*2+R)
    counts=[];balance=[];out=dict(K=K,R=R,C=C)
    for name,label,cut in [('raw',L*0,0),('CR',L,40),('KR',K*2+R,15)]:
        wt=np.zeros_like(K,float);kept=[]
        for code in range(1 if name=='raw' else 4 if name=='CR' else 22):
            sel=label==code
            cnt=sel.sum((0,2));ng=sel.any(2).sum(0)
            use=ng.min()>=cut
            if use:
                kept.append(code)
                wt+=sel/cnt[None,:,None]
            for j,lim in enumerate(levels[1:]):
                counts.append(dict(method=name,limit=lim,cell=code,worlds=cnt[j],groups=ng[j],included=int(use)))
        wt/=len(kept)
        avg=lambda a:(a*wt).sum((0,2))
        assert np.allclose(avg(1),1)
        if name!='raw':
            for v in (C,R,C*R):
                assert np.ptp(avg(v))<1e-10
            if name=='CR':assert 0<avg(C)[0]<1 and 0<avg(R)[0]<1
        print(name,kept)
        for j,lim in enumerate(levels[1:]):
            w=wt[:,j]
            balance.append(dict(method=name,limit=lim,n=(w>0).sum(),groups=(w.sum(1)>0).sum(),ess=1/(w*w).sum(),group_ess=1/(w.sum(1)**2).sum(),max_weight=w.max(),contact=avg(C)[j],reversal=avg(R)[j],both=avg(C*R)[j],action_contact=avg(K/10)[j],pair_contact=avg(1-(10-K)*(9-K)/90)[j]))
        out[name]=wt;out[name+'_cells']=kept
    write('counts',counts);write('balance',balance)
    np.savez_compressed('match.npz',**out)
    Path('live/phase').write_text('配比已锁定    ·    三档各保留 3 个共同组合，准备五种方法的同条件比较')
    Path('live/note').write_text('上表为原始计数。标准化后各档触限率 33.33%，反转率 66.67%。缺格不补造数据。')
