from control import *
import control
class NearOnly(EarlyPolicy):
    @t.inference_mode()
    def __call__(self,seq,u):
        x=seq[-1]
        a=t.zeros(len(u),8,5);a[:,0]=t.tensor(u)
        p=self.net(t.tensor(x,dtype=t.float32).expand(len(u),-1),t.tensor(history(seq)).expand(len(u),-1),a)[0].numpy()
        score=np.linalg.norm(x[:2]*10+p[:,0],axis=1)+.4*np.linalg.norm(p[:,0],axis=1)
        score+=.035*(u*u).sum(1)+.018*((x[12:17]+u)**2).sum(1)
        j=int(score.argmin())
        self.pred.append(p[j].tolist())
        return j,p[j,0]
def init():
    control.init_models()
    control.EarlyPolicy=NearOnly
if __name__=='__main__':
    assert SPLIT=='new'
    jobs=[(ix,s,m) for ix in range(72) for s in SEEDS for m in MODES if flags(m)[2]]
    with mp.get_context('spawn').Pool(10,initializer=init) as pool,open('near.jsonl','w') as f:
        for idx,r in enumerate(pool.imap(job,jobs),1):
            print(json.dumps(r,default=float),file=f,flush=True)
            if idx%24==0:status(f'Near-only scoring | same weights | {idx}/{len(jobs)} | 3 seeds | Q close')
    status('All tests complete | selected paired trials | Q close')
