import sys, json, hashlib
from pathlib import Path
import numpy as np
import torch as t
BASE=Path('../04f_probe')
sys.path.insert(0,str(BASE.resolve()))
from models import Net,MODELS,SEEDS,features
lock=json.loads((BASE/'lock.json').read_text())['plan']['sha256']
for k,sha in lock.items():
    if k.startswith(('dev/','train/','weights/')) or k in ('physics.py','models.py'):
        assert hashlib.sha256((BASE/k).read_bytes()).hexdigest()==sha
def data(name):
    assert name in ('train','dev')
    return dict(np.load(BASE/name/'obs.npz'))
def truth(name):
    assert name in ('train','dev')
    return np.load(BASE/name/'truth.npz')['y']
def scale(z,stats):
    if stats is None:
        return z
    mu,sd=stats
    v=z.copy()
    v[..., :2,:6]=(z[...,:2,:6]-mu)/sd
    return v
def train_inputs():
    train=data('train')
    z=np.stack([features(train,'train',1,e).reshape(-1,4,8) for e in range(36)])
    vals=z[:,:,:2,:6].astype(float).reshape(-1,6)
    return z,np.stack((vals.mean(0),vals.std(0)))
