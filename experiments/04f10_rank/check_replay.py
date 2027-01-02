"""Reconcile all embedded traces and all 720 selectable predictions with simulation and model output."""
import json
from pathlib import Path
import numpy as np
from generate import group,levels
s=Path('replay.html').read_text()
decoder=json.JSONDecoder()
cases=decoder.raw_decode(s.split('const cases=',1)[1])[0]
answers=decoder.raw_decode(s.split(',answers=',1)[1])[0]
assert {(v['limit'],v['force']) for v in cases}=={(j,k) for j in [128,152,180] for k in (4.5,5.)}
assert set(answers)=={'MLP','MLP-JEPA','GRU','GRU-JEPA','10NN'}
for i,c in enumerate(cases):
    g=c['g'];j=levels.index(c['limit']);k=int(c['force']==5)
    row,p=group(g,True)
    assert c['first']==row[7][j,:,k,0].tolist()
    assert c['mass']==row[0][::2,0].tolist()
    np.testing.assert_allclose(c['pos'],np.column_stack([np.full(2,row[-1]),p[j,:,0,k]]),atol=5.1e-9,rtol=0)
    for m in answers:
        for si,seed in enumerate([2701,2702,2703]):
            key='10NN_distance' if m=='10NN' else m
            out=np.load(f'pred/out_{key}_{seed}.npy',mmap_mode='r')[g,j-1,:,:,k,:2]
            y=np.load(f'pred/{m}_{seed}.npy',mmap_mode='r')[g,j-1,:,:,k,0]
            a=np.asarray(answers[m][i][si])
            assert a.shape==(8,2,3)
            np.testing.assert_array_equal(a[:,:,:2],out.transpose(1,0,2))
            np.testing.assert_allclose(a[:,:,2],c['limit']-(row[-1]+y.T),rtol=0,atol=1e-10)
print('6 replay cases, 720 model/seed/draw combinations, both worlds passed')
