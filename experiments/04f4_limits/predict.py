from fit import *
from multiprocessing import Pool
def test(s):
    z=scale(measurements(s),stats)[:,:,:,1,:].reshape(-1,8)
    out=np.zeros((4,len(z),10,2))
    query=np.c_[np.repeat(dv['x'].reshape(200,16),16,0),z]
    f0=np.repeat(dv['f'][:,-1],16)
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
            for k in range(4):
                y=bank[k]
                a=y[idx].mean(1)
                a[:,9]=(y[idx,lo]*(1-u[...,None])+y[idx,hi]*u[...,None]).mean(1)
                out[k,start:start+len(q)]+=a
        for arm in ['true','hidden']:publish(f'10NN_{s}_{arm}',{'n':e+1})
    nearest=np.argmin(abs(np.array(limits)[:,None]-np.array(limits[:3])),axis=1)
    out=out.reshape(4,200,2,8,10,2)/36
    np.testing.assert_allclose(out[:3].mean(0),out[3],atol=1e-10)
    save('10NN',s,out[nearest],out[3])
    with t.no_grad():
        for model in MODELS:
            pair=[]
            for arm in ('true','hidden'):
                name=f'{model}_{s}_{arm}'
                net=network(model)
                net.load_state_dict(t.load('weights/'+name+'.pt',weights_only=True))
                assert sig(net)==audit[name]
                net=net.double().eval()
                h=net.encode(t.from_numpy(dv['x'])).repeat_interleave(16,0)
                f=t.from_numpy(dv['f']-3).repeat_interleave(16,0)
                vals=[]
                for l in limits:
                    lv=[(l-142)/24,1] if arm=='true' else [0,0]
                    ctx=t.cat((h,t.from_numpy(z),t.tensor([lv],dtype=t.float64).expand(len(z),2)),1)
                    def run(a):
                        inp=t.cat((ctx[:,None,:32].expand(-1,10,-1),a[:,:,None],ctx[:,None,32:].expand(-1,10,-1)),2)
                        return net.head(net.dyn(inp))*20
                    y=run(f)
                    assert t.allclose(run(f.flip(1)).flip(1),y,atol=1e-10,rtol=0)
                    vals.append(y.numpy().reshape(200,2,8,10,2))
                if arm=='hidden':assert all(np.array_equal(v,vals[0]) for v in vals)
                pair.append(np.stack(vals))
            save(model,s,pair[0],pair[1][0])
    print('verified',s,flush=True)
def save(m,s,real,hidden):
    assert np.isfinite(real).all() and np.isfinite(hidden).all()
    np.savez_compressed(f'pred/{m}_{s}.npz',real=real,hidden=hidden)
if __name__=='__main__':
    assert Path('audit.json').exists()
    audit={f"{v['model']}_{v['seed']}_{v['arm']}":v['final'] for v in json.loads(Path('audit.json').read_text())}
    Path('pred').mkdir()
    tr=data('train');dv=data('dev')
    target=np.load('train.npz')['y'][:,:,:,:,-1,:].transpose(1,0,2,3,4).reshape(3,1200,10,2)
    bank=np.concatenate((target,target.mean(0,keepdims=True)),axis=0)
    a,stats=train_inputs();np.testing.assert_array_equal(stats,np.load('stats.npy'))
    ztrain=scale(a,stats)[:,:,1,:].copy()
    Path('live/phase').write_text('近邻检索与模型推理    ·    使用共同噪声，核对动作重排及隐藏输入')
    with Pool(3) as pool:pool.map(test,SEEDS)
    Path('live/phase').write_text('五种方法预测完成    ·    正在计算 45 对动作的幅度比、方向余弦和选力损失')
