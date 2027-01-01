"""Independent physical, single-row network, permutation and metric checks."""
import csv
from fit import *
from itertools import permutations,combinations
rows=list(csv.DictReader(open('seeds.csv')))
d=np.load('dev.npz')
tr=np.load('train.npz')
assert list(d['limits'])==limits and set(limits[3:]).isdisjoint(tr['limits'])
assert not np.intersect1d(data('train')['f'][:,-1],data('dev')['f'][:,-1]).size
prior=np.load('../04f3_heads/mechanics.npz')
pos=prior['pos'][:,0].reshape(200,2,2,10,160)
off=np.load(BASE/'dev/raw.npz')['pos'][:,:,159].reshape(200,2,2)
truth118=(pos[:,:,:,:,19::20]-off[...,None,None]).transpose(0,1,3,4,2)
np.testing.assert_allclose(truth118,d['y'][:,0],atol=1e-9,rtol=0)
assert np.array_equal(prior['active'][:,0].reshape(200,2,2,10,-1).any((2,4)),d['active'][:,0])
a=json.load(open('audit.json'));assert len(a)==24
for s in SEEDS:
    assert len(set(r['order_data'] for r in a if r['seed']==s))==1
    for b in ['GRU','MLP']:
        assert len(set(r['init'] for r in a if r['seed']==s and r['model'].startswith(b)))==1
stats=np.load('stats.npy')
X=data('dev')
archive=np.load('paired.npz')
Y=d['y'][:,:,:,:,-1]
gaps=np.abs(Y[...,0]-Y[...,1])
W=np.random.default_rng(42440).multinomial(200,np.ones(200)/200,size=10000)/200
count=0
for model in [*MODELS,'10NN']:
 for si,seed in enumerate(SEEDS):
    db=np.load(f'pred/{model}_{seed}.npz')
    y=db['real'];h=db['hidden']
    if model=='10NN':
        orig=np.load(f'../04f2_diagnosis/pred/10NN_std_{seed}.npy')[:,:,:,1]
        np.testing.assert_allclose(y[0],orig,rtol=1e-6,atol=1e-5)
        assert np.array_equal(y[3:],y[:3])
    else:
        for arm in ['true','hidden']:
            net=network(model)
            net.load_state_dict(t.load(f'weights/{model}_{seed}_{arm}.pt',weights_only=True))
            net.double().eval()
            z=scale(measurements(seed),stats)
            with t.no_grad():
                for l in range(6):
                    k,w,b,f=17+l,l%2,l+1,9-l
                    v=[(limits[l]-142)/24.,1.] if arm=='true' else [0.,0.]
                    u=t.from_numpy(np.r_[z[k,w,b,1],v][None])
                    r=net(t.from_numpy(X['x'][k:k+1]),t.tensor([[X['f'][k,f]-3]],dtype=t.float64),u)[0].numpy()[0]*20
                    ref=y[l,k,w,b,f] if arm=='true' else h[k,w,b,f]
                    np.testing.assert_allclose(r,ref,atol=1e-9,rtol=0)
    for base,tag in [(0,'seen'),(3,'unseen')]:
        options=list(range(base,base+3))
        for cond in ['real','hidden','shuffled']:
            obs=[options] if cond!='shuffled' else [o for o in permutations(options) if all(b!=c for b,c in zip(options,o))]
            losses=[]
            for o in obs:
                for l,x in zip(options,o):
                    p=h if cond=='hidden' else y[x]
                    g=np.abs(p[...,0]-p[...,1])
                    assert ((g==g.max(-1,keepdims=True)).sum(-1)==1).all()
                    choice=g.argmax(-1)
                    chosen=np.take_along_axis(gaps[:,l],choice,-1)
                    losses.append((gaps[:,l].max(-1,keepdims=True)-chosen).mean((1,2)))
            np.testing.assert_allclose(archive[f'{model}_{cond}_{tag}'][si],np.mean(losses,0),rtol=0,atol=1e-10)
            count+=1
    # Independently compute unseen real magnitude and direction with force-pair loop.
    ratios=[];cosines=[]
    for i,j in combinations(range(10),2):
        t1=Y[:,3:,:,i]-Y[:,3:,:,j]
        t2=y[3:,:,:,:,i].transpose(1,0,2,3,4)-y[3:,:,:,:,j].transpose(1,0,2,3,4)
        x1,x2=t1[...,0,None],t1[...,1,None]
        y1,y2=t2[...,0],t2[...,1]
        u=np.hypot(x1,x2);v=np.hypot(y1,y2)
        ratios.append(np.where(u>1e-8,v/u,np.nan))
        cosines.append(np.where(u>1e-8,(x1*y1+x2*y2)/(u*v+1e-12),np.nan))
    row=next(r for r in rows if r['model']==model and int(r['seed'])==seed and r['domain']=='unseen' and r['condition']=='real')
    for key,stat in [('mag',np.nanmedian(ratios)),('cosine',np.nanmedian(cosines)),('cos_mean',np.nanmean(cosines))]:
        assert abs(float(row[key])-stat)<1e-10
print('Verified 118 mm trajectories, training matches, 144 network checks, 3 neighbour references,',count,'paired loss vectors, 45 aggregate action metrics.')
# Exploratory direct paired baseline check
a=archive['GRU_real_unseen']-archive['10NN_real_unseen']
print('Exploratory GRU minus 10NN:',a.mean(),np.percentile(W@a.mean(0),[2.5,97.5]),a.mean(1))
