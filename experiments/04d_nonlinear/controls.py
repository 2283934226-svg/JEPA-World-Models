from physics import simulate
import numpy as np,csv
d=np.load('data.npz')
p=d['position'][601:]
f=d['force'][601:]
gap=abs(p[:,:,0,-1]-p[:,:,1,-1])
without=[]
for fs,(a,u,b,v,_) in zip(f,d['parameters'][601:]):
    tr=np.stack([simulate(a,u,fs,False),simulate(b,v,fs,False)],1)
    without.append(abs(tr[:,0,-1]-tr[:,1,-1]))
np.save('unlimited.npy',without)
for name,g in [('limit',gap),('free',np.array(without))]:
    print(name,'optimal distribution',np.bincount(g.argmax(1),minlength=10))
    for key,j in [('5N',np.full(120,8)),('1N',np.zeros(120,int)),('farthest',abs(f-f[:,[-1]]).argmax(1))]:
        r=g.max(1)-g[np.arange(120),j]
        print(key,(r<1e-8).sum(),r.mean())
print('best changed',sum(np.argmax(without,1)!=gap.argmax(1)))
print('limit reached',np.mean(d['peak'][601:].max(2)>118),'max overrun',d['peak'][601:].max()-118)
print('demo',abs(d['demo'][:,0,-1]-d['demo'][:,1,-1]))
