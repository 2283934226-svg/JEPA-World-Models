from experiment import *
import sys,time,csv
sys.path.insert(0,'../Fast-JEPA/training')
import torch as t
from fast_world_model import FastWorldModel
t.set_num_threads(2)
def data(name,n):
    f=Path(name+'.jsonl')
    while not f.exists() or f.read_bytes().count(b'\n')<n:time.sleep(2)
    rows=list(map(json.loads,f.read_text().splitlines()))
    assert len(rows)==n
    Z=[];U=[];Y=[];M=t.zeros(n,2,9);mask=t.zeros(n,2)
    for i,r in enumerate(rows):
        assert r['j']==i%4 and r['index']==i//4%9
        assert all(r[k]==rows[i//4*4][k] for k in ('spawn','target','mass','mu','obj','rgb'))
        if r['actual_mu']!=None:assert abs(r['actual_mu']-r['mu'])<1e-6
        if r['passed']:assert r['max_overlap_mm']<=.5 and r['max_relative_slip_mm']<=6 and r['placement_error_mm']<=33 and r['actual_mu']!=None
        feat=no.geom_feature(r['obj']).copy();feat[5:]*=40
        rgb=np.array(r['rgb'])
        Z.append(np.r_[feat,rgb[:2]/.006,(rgb[2:]-[.02,.12])/[.036,.025],np.zeros(19)])
        a=np.array(r['params'])
        u=np.r_[np.tanh(a[:10]),np.sin(np.deg2rad(a[10])),np.cos(np.deg2rad(a[10])),a[11:13]/[90,35],a[13:16]/.02,a[16:],][:22]
        u[-4:]/=[35,5,2,.04]
        U.append(np.column_stack([np.tile(u,(3,1)),np.eye(3)]))
        Y.append([float(r['passed']),float(r['reason']=='penetration limit'),min(1.,r['max_relative_slip_mm']/12)])
        for j,v in enumerate(r['trace']):M[i,j]=t.tensor(v);mask[i,j]=1
    return rows,*[t.tensor(np.array(x),dtype=t.float32) for x in (Z,U,Y)],M,mask
def net():return FastWorldModel(32,25,1,2,16,64,2,64,2,16,.05,64)
def rank(models,z,u):
    with t.no_grad():
        f=t.stack([m.eval()(z,u)[:,-1,:3] for m in models])
        return (f[:,:,0].sigmoid()-.6*f[:,:,1].sigmoid()).mean(0).reshape(-1,4).numpy()
if __name__=='__main__':
    rows,z,u,y,mid,mask=data('train',1152)
    valid=t.tensor([r['obj'] in (3,9,15,23,27,30,31) for r in rows])
    train=(~valid).nonzero().flatten()
    seen=mid[mask.bool() & (~valid)[:,None]];mu=seen.mean(0);sd=seen.std(0).clamp_min(.001)
    mid=((mid-mu)/sd).clamp(-4,4)
    t.manual_seed(12601)
    nets=[net() for _ in range(3)]
    opts=[t.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.02) for m in nets]
    best=(-1,)
    for ep in range(1,41):
        for m,opt in zip(nets,opts):
            m.train()
            for ix in train[t.randperm(len(train))].split(64):
                pred=m(z[ix],u[ix]);f=pred[:,-1,:3]
                world=((pred[:,:2,:9]-mid[ix]).square().mean(-1)*mask[ix]).mean()
                loss=.3*world+t.nn.functional.binary_cross_entropy_with_logits(f[:,:2],y[ix,:2])+.4*(f[:,2]-y[ix,2]).square().mean()
                opt.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if ep%2==0:
            idx=rank(nets,z[valid],u[valid]).argmax(1)
            g=y[valid].reshape(-1,4,3)[np.arange(len(idx)),idx]
            key=int(g[:,0].sum()),-int(g[:,1].sum())
            print(ep,key)
            if key>best:
                best=key;t.save(dict(epoch=ep,weights=[m.state_dict() for m in nets],mu=mu,sd=sd),'v12.pt')
    ck=t.load('v12.pt',weights_only=True);print('Frozen',ck['epoch'])
    for m,w in zip(nets,ck['weights']):m.load_state_dict(w)
    R,Z,U,Y,_,_=data('test',288);s=rank(nets,Z,U)
    # Candidate order is nearest-neighbour source coverage order, computed before these tests.
    orders={'NN':np.tile(np.arange(4),(72,1)),'V12':np.argsort(-s,axis=1)}
    with open('paired.csv','w') as f:
        w=csv.writer(f);w.writerow(['object','case','mass','mu','NN_plan','V12_plan','NN_pass','V12_pass','NN_overlap','V12_overlap','success_mask'])
        for i,row in enumerate(R[::4]):
            a,b=R[i*4],R[i*4+orders['V12'][i,0]]
            w.writerow([row['shape'],row['index'],row['mass'],row['mu'],0,b['j'],a['passed'],b['passed'],a['max_overlap_mm'],b['max_overlap_mm'],''.join(str(int(x['passed'])) for x in R[4*i:4*i+4])])
    with open('scores.csv','w') as f:
        w=csv.writer(f);w.writerow(['object','method','n','first','overlap','top2_coverage','all4_coverage'])
        for i in [*no.NOVEL_IDS,None]:
            for method,o in orders.items():
                g=Y.reshape(72,4,3)[np.arange(72)[:,None],o][[k for k,r in enumerate(R[::4]) if not i or r['obj']==i]]
                row=[no.ALL_NAMES[i] if i else 'ALL',method,len(g),int(g[:,0,0].sum()),int(g[:,0,1].sum()),int(g[:,:2,0].amax(1).sum()),int(g[:,:,0].amax(1).sum())]
                print(row);w.writerow(row)
