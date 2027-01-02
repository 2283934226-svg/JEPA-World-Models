import sys
sys.path.insert(0,'../04f4_limits')
from fit import *
from generate import publish
from multiprocessing import Pool
prev=Path('../04f4_limits')
N=6400
def save(m,s,v):
    assert v.shape==(N,3,17,10,2) and np.isfinite(v).all()
    np.save(f'pred/{m}_{s}.npy',v[:,:,:16,7:9,:].reshape(N,3,2,8,2,2))
    np.save(f'pred/ref_{m}_{s}.npy',v[:,:,16,7:9,:])
    print(s,m,flush=True)
def test(s):
    e=np.stack([np.random.default_rng([43111,s,i]).normal(0,.25,(2,8,3,2)) for i in range(N)])
    obs=np.sort(dv['resp'][:,:,None]+e,axis=-1)
    z=np.zeros((N,2,8,8),np.float32)
    z[...,:6]=obs.reshape(N,2,8,6)/20.
    z[...,6]=np.where(dv['f'][:,-1]<=3,1.5,-1.5)[:,None,None]
    z[...,7]=1
    z[...,:6]=(z[...,:6]-stats[0])/stats[1]
    z=np.concatenate((z.reshape(N,16,8),np.zeros((N,1,8),np.float32)),axis=1).reshape(-1,8)
    with t.no_grad():
        for m in MODELS:
            name=f'{m}_{s}_true'
            net=network(m)
            net.load_state_dict(t.load(prev/'weights'/(name+'.pt'),weights_only=True))
            assert sig(net)==audit[name]
            net.double().eval()
            h=net.encode(t.from_numpy(dv['x'])).repeat_interleave(17,0)
            f=t.from_numpy(dv['f']-3).repeat_interleave(17,0)
            vals=[]
            for level in levels:
                lv=t.tensor([[(level-142)/24,1]],dtype=t.float64).expand(len(z),2)
                ctx=t.cat((h,t.from_numpy(z),lv),1)
                def run(b,a):
                    inp=t.cat((b[:,None,:32].expand(-1,10,-1),a[:,:,None],b[:,None,32:].expand(-1,10,-1)),2)
                    return net.head(net.dyn(inp))*20
                y=t.cat([run(b,a) for b,a in zip(ctx.split(1024),f.split(1024))])
                assert t.allclose(run(ctx[:256],f[:256].flip(1)).flip(1),y[:256],atol=1e-10,rtol=0)
                vals.append(y.numpy().reshape(N,17,10,2))
            save(m,s,np.stack(vals,1))
            if s==2701:publish("model",dict(text=f"种子 2701  /  {m} 已完成推理    ·    2702、2703 同步计算"))
    out=np.zeros((3,len(z),10,2))
    query=np.c_[np.repeat(dv['x'].reshape(N,16),17,0),z]
    f0=np.repeat(dv['f'][:,-1],17)
    grid=tr['f'].repeat(2,axis=0)
    for e in range(36):
        X=np.c_[np.repeat(tr['x'].reshape(600,16),2,0),ztrain[e]]
        for start in range(0,len(z),400):
            q=query[start:start+400]
            dist=np.sum(q*q,axis=1,keepdims=True)+(X*X).sum(1)-2*q@X.T
            idx=np.argpartition(dist,9,axis=1)[:,:10]
            fs=grid[idx];tgt=f0[start:start+400,None,None]
            lo=np.where(fs<=tgt,fs,-np.inf).argmax(2)
            hi=np.where(fs>=tgt,fs,np.inf).argmin(2)
            v=grid[idx,lo];w=grid[idx,hi]
            u=np.divide(tgt[:,:,0]-v,w-v,out=np.zeros_like(v),where=w>v)
            assert np.all((u>=0)&(u<=1)) and np.all(w>=v)
            for k in range(3):
                y=bank[k]
                a=y[idx].mean(1)
                a[:,9]=(y[idx,lo]*(1-u[...,None])+y[idx,hi]*u[...,None]).mean(1)
                out[k,start:start+len(q)]+=a

        if s==2701:publish("model",dict(pct=.53+.26*(e+1)/36,text=f"10NN    /    种子 2701 已检索 {e+1} 组训练库，共 36 组    ·    三个种子并行"))
    nearest=np.argmin(abs(np.array(levels)[:,None]-np.array(limits[:3])),axis=1)
    assert nearest.tolist()==[0,1,2]
    save('10NN',s,out[nearest].reshape(3,N,17,10,2).swapaxes(0,1)/36)
if __name__=='__main__':
    audit={f"{v['model']}_{v['seed']}_{v['arm']}":v['final'] for v in json.loads((prev/'audit.json').read_text())}
    Path('pred').mkdir(exist_ok=True)
    tr=data('train')
    with np.load('pool.npz') as d:dv={k:d[k] for k in ('x','resp','f')}
    levels=[128,152,180]
    bank=np.load(prev/'train.npz')['y'][:,:,:,:,-1,:].transpose(1,0,2,3,4).reshape(3,1200,10,2)
    a,stats=train_inputs();np.testing.assert_array_equal(stats,np.load(prev/'stats.npy'))
    ztrain=scale(a,stats)[:,:,1,:].copy()
    Path('live/phase').write_text('正在比较 5 种方法    ·    3 个种子，每个世界各 8 次测量')
    with Pool(3) as pool:pool.map(test,SEEDS)
    Path('live/phase').write_text('预测完成    ·    准备统计外力效应')
    publish('model',dict(text='四组网络权重哈希已核对    /    10NN 已检索全部 36 组训练库'))
    publish('progress',dict(phase='probe',label='模型推理完成    /    读取已冻结的线性探针',detail='校验 4F-9 的标准化、探针与层输出',pct=.8))
