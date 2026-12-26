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
        assert r['j']==i%(8 if name=='test' else 4) and r['index']==i//(8 if name=='test' else 4)%(9 if name=='valid' else 18)
        assert all(r[k]==rows[i//4*4][k] for k in ('spawn','target','mass','mu','obj','rgb'))
        if r['actual_mu']!=None:assert abs(r['actual_mu']-r['mu'])<1e-6
        if r['passed']:assert r['max_overlap_mm']<=.5 and r['max_relative_slip_mm']<=6 and r['placement_error_mm']<=33 and r['actual_mu']!=None
        feat=no.geom_feature(r['obj']).copy();feat[5:]*=40
        rgb=np.array(r['rgb'])
        Z.append(np.r_[feat,rgb[:2]/.006,(rgb[2:]-[.02,.12])/[.036,.025],np.zeros(19)])
        a=np.array(r['params'])
        u=np.r_[np.tanh(a[:10]),np.sin(np.deg2rad(a[10])),np.cos(np.deg2rad(a[10])),a[11:13]/[90,35],a[13:16]/.02,a[16:],][:22]
        u[-4:]/=[35,5,2,.04]
        U.append(np.column_stack([np.tile(u,(3,1)),np.eye(3),np.tile(a[21:25]/.12,(3,1))]))
        Y.append([float(r['passed']),float(r['reason']=='penetration limit'),min(1.,r['max_relative_slip_mm']/12)])
        for j,v in enumerate(r['trace']):M[i,j]=t.tensor(v);mask[i,j]=1
    return rows,*[t.tensor(np.array(x),dtype=t.float32) for x in (Z,U,Y)],M,mask
def net(dim=29):return FastWorldModel(32,dim,1,2,16,64,2,64,2,16,.05,64)
def rank(models,z,u):
    with t.no_grad():
        f=t.stack([m.eval()(z,u)[:,-1,:3] for m in models])
        return (f[:,:,0].sigmoid()-.6*f[:,:,1].sigmoid()).mean(0).reshape(-1,4).numpy()
if __name__=='__main__':
    tr=data('train',144);va=data('valid',72)
    rows=tr[0]+va[0];z,u,y,mid,mask=[t.cat((a,b)) for a,b in zip(tr[1:],va[1:])]
    valid=t.arange(len(rows))>=144
    train=(~valid).nonzero().flatten()
    seen=mid[mask.bool() & (~valid)[:,None]];mu=seen.mean(0);sd=seen.std(0).clamp_min(.001)
    mid=((mid-mu)/sd).clamp(-4,4)
    t.manual_seed(12601)
    nets=[net() for _ in range(3)]
    old=[net(25) for _ in nets]
    for m,o,w in zip(nets,old,t.load('v12.pt',weights_only=True)['weights']):
        o.load_state_dict(w)
        key='prefix_encoder.token_proj.weight'
        w[key]=t.nn.functional.pad(w[key],(0,4))
        m.load_state_dict(w)
    opts=[t.optim.AdamW(m.parameters(),lr=.00065,weight_decay=.02) for m in nets]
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
            Path('fitstatus').write_text(f'Fine-tuning epoch {ep}/40   validation {key[0]}/18')
            if key>best:
                best=key;t.save(dict(epoch=ep,weights=[m.state_dict() for m in nets],mu=mu,sd=sd),'v13.pt')
    ck=t.load('v13.pt',weights_only=True);print('Frozen',ck['epoch'])
    for m,w in zip(nets,ck['weights']):m.load_state_dict(w)
    Path('fitstatus').write_text('Frozen epoch '+str(ck['epoch'])+' | testing')
    R,Z,U,Y,_,_=data('test',288)
    new=t.arange(288)%8<4
    for i in range(0,288,8):
        assert all(R[i][k]==R[i+4][k] for k in ('spawn','target','mass','mu','rgb'))
    idx=rank(nets,Z[new],U[new]).argmax(1)
    methods={'V12':4+rank(old,Z[~new],U[~new,:,:25]).argmax(1),'V12_new_actions':rank(old,Z[new],U[new,:,:25]).argmax(1),'fixed':np.zeros(36,int),'V13':idx}
    selected={str(i):[R[k*8+idx[k]]['params'] for k in range(36) if R[k*8]['obj']==i] for i in [39,40]}
    Path('selected.tmp').write_text(json.dumps(selected));Path('selected.tmp').replace('selected.json')
    with open('scores.csv','w') as f,open('paired.csv','w') as h:
        w=csv.writer(f);w.writerow(['method','object','n','success','overlap','any4'])
        q=csv.writer(h);q.writerow(['method','object','case','mass','mu','plan','pass','reason','peak_overlap_mm','slip_mm'])
        for method,choices in methods.items():
            g=[R[8*k+j] for k,j in enumerate(choices)]
            for x in g:q.writerow([method,x['shape'],x['index'],x['mass'],x['mu'],x['j'],x['passed'],x['reason'],x['max_overlap_mm'],x['max_relative_slip_mm']])
            for a,b in ((0,18),(18,36),(0,36)):
                sub=g[a:b];p=4 if method=='V12' else 0
                row=[method,sub[0]['shape'] if b-a==18 else 'all',b-a,sum(x['passed'] for x in sub),sum(x['reason']=='penetration limit' for x in sub),sum(any(x['passed'] for x in R[8*k+p:8*k+p+4]) for k in range(a,b))]
                print(row);w.writerow(row)
    Path('fitstatus').write_text('JEPA test replay   |   V13 '+str(row[3])+'/36   |   Q to close')
