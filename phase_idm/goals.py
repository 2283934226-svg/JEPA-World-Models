from learn import *
H=(1,4,8)
class Goals(nn.Module):
 def __init__(self):
    super().__init__()
    self.enc=nn.Sequential(nn.Linear(28,64),nn.SiLU(),nn.Linear(64,40),nn.LayerNorm(40))
    self.history=nn.Sequential(nn.Linear(124,96),nn.SiLU(),nn.Linear(96,48))
    self.roll=nn.Sequential(nn.Linear(48,96),nn.SiLU(),nn.Linear(96,120))
    self.out=nn.Sequential(nn.Linear(40,64),nn.SiLU(),nn.Linear(64,len(dims)))
    self.refine=nn.Sequential(nn.Linear(48+2*len(dims)+2,64),nn.SiLU(),nn.Linear(64,len(dims)))
    for name,size in [('mu',32),('sd',32),('scale',(3,len(dims)))]:self.register_buffer(name,t.ones(size))
 def encode(self,x):
    return self.enc(((x[...,:28]-self.mu[:28])/self.sd[:28]).clamp(-5,5))
 def forward(self,hist,mask):
    z=self.encode(hist)
    h=self.history(t.cat([z.flatten(1),hist[:,-1,28:]],1))
    latent=self.roll(h).reshape(-1,3,40)+z[:,-1,None,:]
    raw=self.out(latent)
    far=raw[:,1:]*mask[:,1:,None]
    delta=self.refine(t.cat([h,far.flatten(1),mask[:,1:]],1))
    return t.cat([raw[:,:1]+delta[:,None],far],1),latent
def fit(seed,kind,multi):
 t.manual_seed(seed)
 net=Goals()
 net.mu.copy_(X.mean(0));net.sd.copy_(X.std(0).clamp_min(.001))
 for j in range(3):
    net.scale[j].copy_(Y[valid[:,j],j].abs().quantile(.75,dim=0).clamp_min(.0005))
 ema=copy.deepcopy(net).requires_grad_(False)
 mask=valid.float()
 if not multi:mask[:,1:]=0
 opt=t.optim.AdamW(net.parameters(),lr=.002)
 for ep in range(32):
    for b in t.randperm(len(X)).split(192):
        out,z=net(hist[b],mask[b])
        l=nn.functional.smooth_l1_loss(out,(Y[b]/net.scale).clamp(-6,6),reduction='none').mean(2)
        if kind=='JEPA':l=l+.2*(z-ema.encode(F[b])).square().mean(2)
        w=mask[b]*t.tensor([1.,.5,.35])
        loss=(l*w).sum()/w.sum()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
        if kind=='JEPA':
            with t.no_grad():
                for p,q in zip(ema.enc.parameters(),net.enc.parameters()):p.lerp_(q,.03)
    if ep%8==7:
        s=f"{kind} {seed} | {'80/320/640' if multi else '80'}ms | {ep+1}/32 | demo replay"
        print(s);Path('status').write_text(s)
 t.save(net.state_dict(),f"{'multi' if multi else 'one'}_{kind}_{seed}.pt")
if __name__=='__main__':
 import sys
 a=t.tensor(np.load('goals.npz')['x'],dtype=t.float32)
 r,k=t.meshgrid(t.arange(len(a)),t.arange(19),indexing='ij')
 r,k=r.flatten(),k.flatten()
 hist=a[r[:,None],(k[:,None]+t.tensor([-2,-1,0])).clamp_min(0)]
 X=hist[:,-1]
 end=k[:,None]+t.tensor(H)
 valid=end<20
 F=a[r[:,None],end.clamp_max(19)]
 Y=F[:,:,dims]-X[:,None,dims]
 print('samples',len(a),valid.sum(0))
 for multi in [True,False]:
    for kind in ['MLP','JEPA']:fit(int(sys.argv[1]),kind,multi)
