"""Linear readouts. Frozen net input order is copied from 4F-4, checked against infer10."""
from generate import publish
from infer10 import network,prev,t,sig,MODELS,SEEDS
import numpy as np,json,csv
from pathlib import Path
from multiprocessing import Pool
n=3200
M=n*3*2*8*2
reg=1e-4
shape=(2*n,3,2,8,2)
db=dict(np.load('pool.npz'))
pos=db['limits'][None,1:4,None,None]-db['origin'][:,None,None,None]
expand=lambda v:np.broadcast_to(v,shape).reshape(-1)
cap=expand(pos[:,:,:,None])
actions=expand(np.array([1.5,2.]))
limits=expand(((db['limits'][1:4]-142)/24)[None,:,None,None,None])
audit={f"{v['model']}_{v['seed']}":v for v in json.loads((prev/'audit.json').read_text()) if v['arm']=='true'}
stats=np.load(prev/'stats.npy')
def inputs(s):
    e=np.stack([np.random.default_rng([43011,s,i]).normal(0,.25,(2,8,3,2)) for i in range(2*n)])
    z=np.zeros((2*n,2,8,8),np.float32)
    z[...,:6]=np.sort(db['resp'][:,:,None]+e,axis=-1).reshape(2*n,2,8,6)/20
    z[...,:6]=(z[...,:6]-stats[0])/stats[1]
    z[...,6]=np.where(db['f'][:,-1]<=3,1.5,-1.5)[:,None,None];z[...,7]=1
    return z
def model(m,s,random=False):
    t.manual_seed(s);net=network(m);entry=audit[f'{m}_{s}']
    assert sig(net)==entry['init']
    if not random:
        net.load_state_dict(t.load(prev/'weights'/f'{m}_{s}_true.pt',weights_only=True))
        assert sig(net)==entry['final']
    return net.eval().requires_grad_(False).double()
def hidden(m,s,z,random):
    net=model(m,s,random)
    with t.no_grad():
        ctx=net.encode(t.from_numpy(db['x'])).numpy()
        states=np.empty((2*M,32))
        for b in range(0,len(ctx),100):
            sl=slice(b*96,(b+100)*96)
            v=np.broadcast_to(z[b:b+100,None,:,:,None],(100,3,2,8,2,8)).reshape(-1,8)
            row=np.column_stack((ctx[b:b+100].repeat(96,axis=0),actions[sl],v,limits[sl],np.ones(len(v))))
            states[sl]=net.dyn(t.from_numpy(row)).numpy()
        if not random:
            ref=pred(m,s)
            np.testing.assert_allclose(net.head(t.from_numpy(states)).numpy()*20,ref,atol=1e-8,rtol=0)
    return states
def pred(m,s):
    return np.load(f'pred/{m}_{s}.npy',mmap_mode='r').reshape(2*M,2)
def features(s):
    z=inputs(s)
    yield 'force_limit',np.column_stack((actions,limits))
    h=np.column_stack((db['x'].reshape(2*n,16).repeat(96,axis=0),actions,limits))
    yield 'history',h
    yield 'raw',np.column_stack((h,np.broadcast_to(z[:,None,:,:,None],shape+(8,)).reshape(2*M,8)))
    del h
    for m in ('MLP','GRU'):
        yield m+'_random',hidden(m,s,z,True)
    for m in MODELS:
        states=hidden(m,s,z,False)
        yield m,states
        if m=='GRU-JEPA':yield 'permuted',states
        del states
    for m in [*MODELS,'10NN']:
        v=pred(m,s)
        yield m+'_head',v
        yield m+'_distance',cap[:,None]-v

def run(s):
    readouts=dict(np.load(f'../04f9_probe/probe_{s}.npz'))
    for name,z in features(s):
        if name not in ['raw','history','GRU_random','MLP_random',*MODELS,'10NN_distance']:continue
        mu,sd,*W=readouts[name]
        out=((z-mu[:-1])/sd[:-1])@np.array(W)[:,:-1].T+np.array(W)[:,-1]
        assert np.isfinite(out).all()
        np.save(f'pred/out_{name}_{s}.npy',out.reshape((2*n,3,2,8,2,3)))
        print(name,s,flush=True)
if __name__=='__main__':
    with Pool(3) as pool:pool.map(run,SEEDS)
    answers={}
    for m in [*MODELS,'10NN']:
        key=m if m!='10NN' else '10NN_distance'
        answers[m]=[]
        for c in json.loads(Path('live/samples.json').read_text()):
            g=c['g'];j=[128,152,180].index(c['limit']);k=int(c['force']==5)
            sets=[]
            for s in SEEDS:
                p=np.load(f'pred/out_{key}_{s}.npy',mmap_mode='r')[g,j,:,:,k,:2]
                r=c['limit']-db['origin'][g]-np.load(f'pred/{m}_{s}.npy',mmap_mode='r')[g,j,:,:,k,0]
                sets.append(np.concatenate((p,r[:,:,None]),-1).transpose(1,0,2).tolist())
            answers[m].append(sets)
    publish('answers',answers)
    publish('progress',dict(phase='stats',label='预测已完成    /    可以切换模型与种子',detail='正在核对配对、差值、分层与统计区间',pct=.90))
