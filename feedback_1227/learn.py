from visual import *
SEEDS=(2701,2702,2703)
def feature(a):
    a=np.asarray(a)
    return np.r_[np.tanh(a[:10]),np.sin(np.deg2rad(a[10])),np.cos(np.deg2rad(a[10])),a[11:13]/[90,35],a[13:16]/.02,a[16],a[17:]/[35,5,2,.04]].astype('float32')
def network():
    return JEPA(encoder=Encoder(),predictor=nn.Identity(),action_encoder=nn.Linear(28,16),intent_actor=IntentActionActor(embed_dim=32,action_emb_dim=16,action_dim=28,hidden_dim=96,depth=2,min_log_std=-2),fast_horizon=3,fast_kwargs=dict(transformer_depth=1,transformer_heads=2,transformer_dim_head=16,transformer_mlp_dim=64,depth=2,mlp_dim=64,value_heads=2,value_dim_head=16,action_fusion_hidden_dim=64))
class Feedback(nn.Module):
    def __init__(self):
        super().__init__()
        self.map=nn.Sequential(nn.Linear(34,48),nn.Tanh(),nn.Linear(48,32))
        nn.init.zeros_(self.map[-1].weight);nn.init.zeros_(self.map[-1].bias)
    def forward(self,z,readings):
        sig=t.log1p(readings.clamp_min(0)/readings.new_tensor([3.,5.])).clamp_max(4)
        v=t.cat([z,sig],1)
        ref=t.cat([z,t.zeros_like(sig)],1)
        return z+self.map(v)-self.map(ref)
def load(seed,mode):
    state=t.load(f'{mode}_{seed}.pt',weights_only=True)
    net=network();net.load_state_dict(state['weights']);net.eval()
    fb=Feedback();fb.load_state_dict(state['feedback']);fb.eval()
    return net,fb
def train(seed,mode):
    t.manual_seed(seed)
    rng=np.random.default_rng(80000+seed)
    rows=list(map(json.loads,open('train.jsonl')))
    dat=np.load('signals.npz')
    n=t.tensor(dat['n']);X=pixels(dat['x']);U=t.zeros(len(rows),3,28)
    sensor=t.tensor(dat['sensor'])
    menus=np.stack([menu(r['obj']) for r in rows])
    ids=np.array([r['j'] for r in rows]);idx=np.arange(len(rows))
    assert np.allclose(menus[idx,ids],[r['a'] for r in rows])
    U[:,1:,26:]=t.tensor([r['steps'] for r in rows])
    m=network();reg=SIGReg(num_proj=128,merge_time_into_batch=True)
    opt=t.optim.AdamW(m.parameters(),lr=.0006)
    records=[]
    for ep in range(1,26):
        order=rng.random((len(rows),4)).argsort(1) if mode=='random' else np.tile(np.arange(4),(len(rows),1))
        slots=(order==ids[:,None]).argmax(1)
        shuffled=menus[idx[:,None],order]
        actions=shuffled[idx,slots]
        assert np.array_equal(actions,menus[idx,ids])
        records.append(order)
        U[:,0,:4]=t.eye(4)[slots]
        U[:,0,4:26]=t.tensor(np.stack([feature(a) for a in actions]))
        losses=[]
        for h in [3,2,1]:
            subset=t.where(n>=h)[0]
            for ix in subset[t.randperm(len(subset))].split(64):
                st=n[ix]-h
                xx=X[ix[:,None],st[:,None]+t.arange(h+1)]
                act=U[ix[:,None],st[:,None]+t.arange(h)]
                z=m.encode({'pixels':xx})['emb']
                wm,_=fast_prediction_loss(m,z,act)
                prev=U[ix,(st-1).clamp_min(0)].clone();prev[st==0]=0
                old=t.cat([prev[:,None],act[:,:-1]],1)
                local=m.action_nll(z[:,:-1],z[:,1:]-z[:,:-1],old,act)['loss']
                far=m.action_nll(z[:,:-1],z[:,-1:]-z[:,:-1],old,act)['loss']
                loss=wm+.08*reg(z.transpose(0,1))+.05*(local+far)
                assert t.isfinite(loss)
                opt.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
                losses.append(wm.item())
        status(f'JEPA | {mode} order | seed {seed} | epoch {ep}/25 | MSE {np.mean(losses):.4f}')
    np.save(f'orders_{mode}_{seed}.npy',np.array(records,dtype=np.uint8))
    m.eval().requires_grad_(False);fb=Feedback()
    if mode=='random':
        # The residual receives only the current frame and current two signals.
        with t.no_grad():
            Z=t.cat([m.encode({'pixels':x})['emb'] for x in X.split(48)])
        batches=[]
        for phase in [1,2]:
            for h in range(1,4-phase):
                ix=t.where(n>=phase+h)[0]
                batches.append((Z[ix,phase],sensor[ix,phase],U[ix,phase:phase+h],Z[ix,phase+h]))
        opt=t.optim.AdamW(fb.parameters(),lr=.002)
        for ep in range(20):
            losses=[]
            for z,sig,u,y in batches:
                pred=m.predict_prefix(fb(z,sig)[:,None],u,last_only=True)[:,0]
                loss=(pred-y).square().mean()
                opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
            if ep in [0,19]:print('feedback prediction MSE',seed,ep,np.mean(losses))
    t.save(dict(weights=m.state_dict(),feedback=fb.state_dict()),f'{mode}_{seed}.pt')
def status(msg):
    print(msg,flush=True)
    Path('status').write_text(msg)
if __name__=='__main__':
    for s in SEEDS:
        for mode in ['random','fixed']:train(s,mode)
