from heads import *
from collections import Counter
with open('audit.json') as fp:audit=json.load(fp)
for key,info in audit.items():
    m=key.rsplit('_',1)[0]
    net=Net(m);net.load_state_dict(t.load(old/f'weights/{key}.pt',weights_only=True))
    assert digest(net.double())==info['before']==info['after']
    assert len(json.loads(Path(key+'.json').read_text())['loss'])==36
assert len(audit)==12
s=np.load('mechanics.npz')
pos=s['pos'];f=s['force'];a=s['active']
assert a.shape==pos.shape==(200,2,4,10,160)
assert not a[:,1].any()
assert not ((pos[:,0,:,:,:-1].max(-1)>118)&~a[:,0].any(-1)).any()
g=abs(pos[:,:,::2,:,-1]-pos[:,:,1::2,:,-1])
print('conflict transition counts',Counter(tuple(row) for row in (~(g.max(-1,keepdims=True)-g<1e-8).all(2).any(-1))))
ref=np.load('paired.npz')
n=0
for file in sorted(Path('scores').glob('*.npy')):
    m,seed=file.stem.rsplit('_',1)
    for h,v in zip(['10NN'] if m=='10NN' else ['A','A1','B','C'],np.load(file)):
        for l in ([0,1] if h in ('10NN','A') else [0]):
            j=v.argmax(-1)
            assert not ((v==v.max(-1,keepdims=True)).sum(-1)>1).any()
            actual=np.take_along_axis(g[:,l],j,axis=2)
            swapped=np.take_along_axis(g[:,l],j[:,::-1],axis=2)
            for key,d in [('U',actual-swapped),('L',g[:,l].max(-1,keepdims=True)-actual)]:
                np.testing.assert_allclose(d.mean((1,2)),ref[f'{m}_{h}_{l}_{key}'][int(seed)-2701],rtol=0,atol=1e-8)
            n+=1
assert n==66
print('OK',n,'paired loss and utility arrays independently verified')
