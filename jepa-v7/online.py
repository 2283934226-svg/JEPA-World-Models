from display import *
import time
sys.path.insert(0,'../Fast-JEPA/training')
from fast_world_model import FastWorldModel
import torch as t
t.set_num_threads(1)
def load():
    global nets,epoch
    ck=t.load('v7.pt',weights_only=True);epoch=ck['epoch'];nets=[]
    for weights in ck['weights']:
        net=FastWorldModel(32,24,1,2,16,64,2,64,2,16,.05,64)
        net.load_state_dict(weights);nets.append(net.eval())
@t.no_grad()
def choose(pickup,goal,est):
    z=t.zeros(10,32);u=t.zeros(10,3,24)
    z[:,:4]=t.tensor(np.r_[pickup/.0055,(goal-[.02,.12])/[.036,.025]])
    z[:,4]=1;z[:,10]=(est-52)/20;z[:,11]=-.2
    for n,p in enumerate(library()):
        u[n,:,:10]=t.tensor(3*np.tanh(p[:10]));u[n,0,7:10]=0;u[n,:,10:13]=t.eye(3)
        u[n,:,13:21]=t.tensor(np.r_[p[10]/180,p[11]/90,p[12]/30,p[13:16]/.02,p[16],p[17]/35])
        u[n,:,21:]=t.tensor(p[18:]/[5,1.4,.045])
    f=t.stack([m(z,u,last_only=True)[:,-1,:3] for m in nets])
    return int((f[:,:,0].sigmoid()-.45*f[:,:,1].sigmoid()+.25*f[:,:,2]).mean(0).argmax())
if __name__=='__main__':
    load()
    watch='--watch' in sys.argv
    if watch:cv2.namedWindow(win,cv2.WINDOW_NORMAL);cv2.resizeWindow(win,1440,1008)
    k=0;d=None
    with open('live.jsonl' if watch else 'unseen.jsonl','a' if watch else 'w') as log:
        try:
            while True:
                if watch:
                    rng=np.random.default_rng(888800+k)
                    case=(*cases(889900+k,[6],1)[0],int(rng.integers(50,71)),int(rng.integers(35,126)),round(float(rng.uniform(.45,1.15)),2))
                else:
                    if k==36:break
                    case=(*cases(77601,[6],36)[k],[53,59,65,71][k//9],[45,90,115][k//3%3],[.55,.9,1.05][k%3])
                if not d or d.d!=case[3]:
                    if d:
                        if watch:d.close()
                        else:d.camera.close()
                    d=Display(case[3]) if watch else Wrist(case[3])
                d.prepare(case)
                j=choose(d.pickup,d.goal,d.est)
                d.caption=f'LIVE #{k+1} P{j}'
                if watch:d.view.azimuth=library()[j,10]+125
                row=d.run7(case,j,d.caption if watch else None,prepared=True)
                print(json.dumps(row),file=log,flush=True)
                print(k+1,case[3:],j,row['reason']);k+=1
        finally:
            if d:
                if watch:d.close();cv2.destroyAllWindows()
                else:d.camera.close()
