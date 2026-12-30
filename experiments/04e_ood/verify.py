"""Independent checks from stored trajectories, weights audit and predictions."""
import csv
import numpy as np
from train import SEEDS,MODELS,SOURCE
from evaluate import OOD

def records(file):
    with open(file) as f:
        return list(csv.DictReader(f))

old=np.load(SOURCE)
aud=records('audit.csv')
assert len(aud)==24
for s in SEEDS:
    rr=[r for r in aud if int(r['seed'])==s]
    assert len({r['order'] for r in rr})==1
    for b in ('GRU','MLP'):
        assert len({r['init'] for r in rr if r['model'].startswith(b)})==1
primary=np.load('eval.npz')
np.testing.assert_array_equal(primary['ID_history'],primary['twin_history'])
np.testing.assert_array_equal(primary['ID_position'],old['position'][601:])
for batch,raw,pred,table in [
    ('primary',primary,np.load('predictions.npz'),'summary.csv'),
    ('repeat',np.load('replication.npz'),None,'replication.csv')]:
    if pred is None:
        pred=raw
    reference={r['method']:r for r in records(table) if r['domain']=='OOD'}
    for dom in OOD:
        a,u,b,v,f,k=raw[dom+'_params'].T
        assert np.all(b-a>.15)
        if dom in ('mass','joint'):
            assert np.all(a>2.)
        else:
            assert np.all((a>=.5)&(b<=2.))
        if dom in ('low_mu','joint'):
            assert np.all(u<.1)
        elif dom=='high_mu':
            assert np.all(v>.5)
        else:
            assert np.all((v>=.1)&(u<=.5))
        assert np.all(k>=30) if dom in ('spring','joint') else np.all(k==20)
        np.testing.assert_allclose(f/a-9.81*u,f/b-9.81*v,atol=1e-12)
    for method,r in reference.items():
        losses=[]
        for dom in OOD:
            actual=raw[dom+'_position'][...,-1]
            gap=np.abs(np.diff(actual,axis=-1)[...,0])
            fs=raw[dom+'_force']
            for s in SEEDS if method in MODELS else (0,):
                if method=='5N':
                    j=fs.argmax(1)
                elif method=='farthest':
                    j=abs(fs-fs[:,[-1]]).argmax(1)
                else:
                    y=pred[f'{dom}_{method}_{s}']
                    j=np.abs(np.diff(y,axis=-1)[...,0]).argmax(1)
                losses.extend(gap.max(1)-gap[np.arange(120),j])
        np.testing.assert_allclose(np.mean(losses),float(r['regret_mm']),atol=1e-10)
        np.testing.assert_allclose(np.mean(np.array(losses)<1e-8),float(r['optimal']),atol=1e-10)
    print(batch,'verified',len(reference),'methods')
