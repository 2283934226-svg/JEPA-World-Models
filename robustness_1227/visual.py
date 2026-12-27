from ppo import *
import sys
sys.path.insert(0,'../Fast-JEPA/training')
import torch as t
from torch import nn
from types import SimpleNamespace
from hybrid_jepa import JEPA
from fast_world_model import fast_prediction_loss
from module import IntentActionActor
from vendor.fast_lewm_module import SIGReg
t.set_num_threads(2)
def pixels(x):
    return t.as_tensor(np.asarray(x)).movedim(-1,-3).float()/127.5-1
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn=nn.Sequential(nn.Conv2d(3,16,5,2,2),nn.GELU(),nn.Conv2d(16,24,3,2,1),nn.GELU(),nn.Conv2d(24,32,3,2,1),nn.GELU(),nn.Flatten(),nn.Linear(1536,32),nn.LayerNorm(32))
    def forward(self,x,**kwargs):
        return SimpleNamespace(last_hidden_state=self.cnn(x)[:,None])
def model():
    return JEPA(encoder=Encoder(),predictor=nn.Identity(),action_encoder=nn.Linear(6,16),intent_actor=IntentActionActor(embed_dim=32,action_emb_dim=16,action_dim=6,hidden_dim=96,depth=2,min_log_std=-2),fast_horizon=3,fast_kwargs=dict(transformer_depth=1,transformer_heads=2,transformer_dim_head=16,transformer_mlp_dim=64,depth=2,mlp_dim=64,value_heads=2,value_dim_head=16,action_fusion_hidden_dim=64))
def mlp():
    return nn.Sequential(nn.Linear(1152+18,112),nn.GELU(),nn.Linear(112,64),nn.GELU(),nn.Linear(64,2))
def blocks(r):
    a=np.zeros((3,6),'float32');a[0,r['j']]=1;a[1:,4:]=r['steps'];return a
if __name__=='__main__':
    seed=int(os.environ['TRAIN_SEED']);t.manual_seed(seed)
    rows=list(map(json.loads,open('train.jsonl')))
    dat=np.load('images.npz');X=pixels(dat['x']);U=t.tensor(np.stack([blocks(r) for r in rows]))
    feats=t.tensor(np.stack([obs(z[0]) for z in dat['x']]))
    labels=t.tensor([[float(r['passed']),float(r['max_overlap_mm']>.5)] for r in rows])
    m=model();reg=SIGReg(num_proj=128,merge_time_into_batch=True)
    baseline=mlp()
    opt=t.optim.AdamW(m.parameters(),lr=.0006)
    optb=t.optim.AdamW(baseline.parameters(),lr=.001)
    n=t.tensor(dat['n'])
    start=time.perf_counter()
    for ep in range(1,26):
        m.train();sums=[]
        for ix in t.randperm(len(X)).split(48):
            y=baseline(t.cat([feats[ix],U[ix].flatten(1)],1))
            bce=nn.functional.binary_cross_entropy_with_logits(y,labels[ix])
            optb.zero_grad();bce.backward();optb.step()
        # Group suffixes by actual length; never supervise padded observations.
        for h in [3,2,1]:
            ids=t.where(n>=h)[0]
            for ix in ids[t.randperm(len(ids))].split(64):
                start_idx=n[ix]-h
                xx=X[ix[:,None],start_idx[:,None]+t.arange(h+1)]
                act=U[ix[:,None],start_idx[:,None]+t.arange(h)]
                z=m.encode({'pixels':xx})['emb']
                wm,_=fast_prediction_loss(m,z,act)
                prev=U[ix,(start_idx-1).clamp_min(0)].clone()
                prev[start_idx==0]=0
                old=t.cat([prev[:,None],act[:,:-1]],1)
                local=m.action_nll(z[:,:-1],z[:,1:]-z[:,:-1],old,act)['loss']
                far=m.action_nll(z[:,:-1],z[:, -1:]-z[:,:-1],old,act)['loss']
                sig=reg(z.transpose(0,1))
                loss=wm+.08*sig+.05*(local+far)
                assert t.isfinite(loss)
                opt.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
                sums.append([wm.item(),sig.item(),local.item(),far.item()])
        print(ep,np.mean(sums,0),flush=True)
        status(f'Visual Fast-JEPA + MLP  |  epoch {ep}/25   prediction MSE {np.mean(sums,0)[0]:.4f}   |   Q close')
    t.save(dict(jepa=m.state_dict(),mlp=baseline.state_dict()),f'visual_{seed}.pt')
    print('train seconds',time.perf_counter()-start)
