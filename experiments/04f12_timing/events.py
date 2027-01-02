import numpy as np
def delta(p):
    gap=abs(p[...,0,:]-p[...,1,:])
    return gap[...,1,:]-gap[...,0,:]
def cohort(db):
    D=delta(db['y'][:,1:4,...,None])[...,0]
    T=db['first'][:,1:4,...,0]
    main=(D.min(-1)<-.1)&(D.max(-1)>.1)&((T[...,1]>0).sum(-1)==1)
    return D,T,main
def mode(v):
    return np.where(v<-.01,0,np.where(v>.01,2,1))
def flip(d,q=.10):
    t=np.max(np.where(d>=-q,np.arange(1,161),0),-1)+1
    return np.where((t<=160)&(np.argmax(d>q,axis=-1)+1<t)&(d>q).any(-1),t,0)
