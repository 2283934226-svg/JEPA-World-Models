"""Run with ../hand-test/env/bin/python pilot.py from comparability."""
from pathlib import Path
import sys,os,time,csv
out=Path(__file__).resolve().parent
seed=int(sys.argv[1]) if len(sys.argv)>1 else 12601
if seed!=12601:out=out/str(seed);out.mkdir(exist_ok=True)
os.chdir(Path(__file__).resolve().parents[1]/'jepa-v12')
sys.path.insert(0,os.getcwd())
from fit import data,net,rank,t,np
from torch import nn
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.m=nn.Sequential(nn.Linear(35,165),nn.GELU(),nn.Linear(165,165),nn.GELU(),nn.Linear(165,165),nn.GELU(),nn.Linear(165,3))
    def forward(self,z,u):
        return self.m(t.cat([z[:,:13],u[:,0,:22]],1))[:,None,:]
rows,z,u,y,mid,mask=data('train',1152)
valid=t.tensor([r['obj'] in (3,9,15,23,27,30,31) for r in rows])
train=(~valid).nonzero().flatten()
seen=mid[mask.bool() & (~valid)[:,None]]
mid=((mid-seen.mean(0))/seen.std(0).clamp_min(.001)).clamp(-4,4)
groups={}
for mode in ['MLP','no_trace','V12']:
    t.manual_seed(seed)
    nets=[(MLP if mode=='MLP' else net)() for _ in range(3)]
    opts=[t.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.02) for m in nets]
    best=(-1,)
    start=time.perf_counter()
    for ep in range(1,41):
        for m,opt in zip(nets,opts):
            m.train()
            for ix in train[t.randperm(len(train))].split(64):
                pred=m(z[ix],u[ix]);f=pred[:,-1,:3]
                world=((pred[:,:2,:9]-mid[ix]).square().mean(-1)*mask[ix]).mean() if mode=='V12' else 0.
                loss=.3*world+t.nn.functional.binary_cross_entropy_with_logits(f[:,:2],y[ix,:2])+.4*(f[:,2]-y[ix,2]).square().mean()
                opt.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if ep%2==0:
            idx=rank(nets,z[valid],u[valid]).argmax(1)
            g=y[valid].reshape(-1,4,3)[np.arange(len(idx)),idx]
            key=int(g[:,0].sum()),-int(g[:,1].sum())
            if key>best:
                best=key;t.save(dict(epoch=ep,weights=[m.state_dict() for m in nets]),out/(mode+'.pt'))
    ck=t.load(out/(mode+'.pt'),weights_only=True)
    for m,w in zip(nets,ck['weights']):m.load_state_dict(w)
    print(mode,'params',sum(p.numel() for p in nets[0].parameters()),'epoch',ck['epoch'],'valid',best,'seconds',round(time.perf_counter()-start,2))
    groups[mode]=nets
R,Z,U,Y,_,_=data('test',288)
orders={'NN':np.zeros(72,int)}
for name,models in groups.items(): orders[name]=rank(models,Z,U).argmax(1)
with open('paired.csv') as f:print('V12 replicated',np.array_equal(orders['V12'],[int(r['V12_plan']) for r in csv.DictReader(f)]))
with open(out/'paired.csv','w') as f:
    w=csv.writer(f);w.writerow(['method','shape','scene','action','success','overlap','airborne_ms','slip_mm','placement_mm','score_ms'])
    for name,o in orders.items():
        g=[R[i*4+j] for i,j in enumerate(o)]
        ms=[]
        if name!='NN':
            for k in range(-20,72):
                i=(k%72)*4; zz,uu=Z[i:i+4],U[i:i+4];st=time.perf_counter_ns()
                rank(groups[name],zz,uu).argmax(1)
                if k>=0:ms.append((time.perf_counter_ns()-st)/1e6)
        for k,r in enumerate(g):
            w.writerow([name,r['shape'],r['index'],r['j'],int(r['passed']),int(r['max_overlap_mm']>.5),r['airborne_ms'],r['max_relative_slip_mm'] if r['airborne_ms'] else '',r.get('placement_error_mm'),ms[k] if ms else ''])
        def med(values):return (len(values),round(float(np.median(values)),3)) if values else None
        print(name,sum(r['passed'] for r in g),sum(r['max_overlap_mm']>.5 for r in g),med([r['max_relative_slip_mm'] for r in g if r['airborne_ms']]),med([r['placement_error_mm'] for r in g if 'placement_error_mm' in r]),med(ms))
