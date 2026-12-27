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
