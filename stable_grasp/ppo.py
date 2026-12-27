from lab import *
def obs(x):
    return np.concatenate([cv2.resize(z,(16,12),interpolation=cv2.INTER_AREA).flatten() for z in [x,goal(x)]]).astype('float32')/127.5-1
def policy():
    from torch import nn
    return nn.Sequential(nn.Linear(1152,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,9))
if __name__=='__main__':
    import torch as t
    t.set_num_threads(2);seed=int(os.environ['TRAIN_SEED']);t.manual_seed(seed)
    rows=list(map(json.loads,open('train.jsonl')))
    x=t.tensor(np.stack([obs(z[0]) for z in np.load('images.npz')['x']]))
    model=policy();opt=t.optim.Adam(model.parameters(),lr=.0006)
    def dist(idx):
        h=model(x[idx])
        return t.distributions.Categorical(logits=h[:,:4]),t.distributions.Normal(h[:,4:8],.45),h[:,8]
    def lp(c,n,j,a):return c.log_prob(j)+n.log_prob(a).sum(1)
    with mp.get_context('spawn').Pool(12,initializer=init) as pool,open(f'on_policy_{seed}.jsonl','w') as out:
        for batch,idx in enumerate(t.randperm(len(x)).split(32)):
            with t.no_grad():
                c,n,val=dist(idx);j=c.sample();a=n.sample();old=lp(c,n,j,a)
            jobs=[(rows[k]['obj'],218000,rows[k]['case'],int(j[q]),a[q].tanh().view(2,2).tolist()) for q,k in enumerate(idx)]
            res=pool.map(episode,jobs)
            for (r,images,_),k in zip(res,idx):
                assert np.allclose(obs(images[0]),x[k].numpy())
                print(json.dumps(r),file=out,flush=True)
            rewards=t.tensor([float(r['passed'])-.6*(r['max_overlap_mm']>.5) for r,_,_ in res])
            adv=rewards-val;adv=(adv-adv.mean())/adv.std().clamp_min(.01)
            for _ in range(5):
                c,n,v=dist(idx);ratio=(lp(c,n,j,a)-old).exp()
                loss=-t.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+.5*(v-rewards).square().mean()-.01*c.entropy().mean()
                opt.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step()
            status(f'PPO training  {(batch+1)*32}/288   |   batch passes {sum(r["passed"] for r,_,_ in res)}/32    |   Q close')
            feed(res[0][0],'PPO train replay')
    t.save(model.state_dict(),f'ppo_{seed}.pt')
