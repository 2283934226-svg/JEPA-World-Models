import sys,json,time,csv
sys.path.insert(0,'../Fast-JEPA/training')
from fast_world_model import FastWorldModel
import torch as T
T.manual_seed(123);T.set_num_threads(4)
r=list(map(json.loads,open('trials.jsonl')))
assert len(r)==408 and all((x['i'],x['j'])==divmod(n,6) for n,x in enumerate(r))
print('Official FastWorldModel | training 48 scenes, holdout 20 | 6 release plans')
for k in range(0,len(r),6):
    assert all(max(abs(a-b) for a,b in zip(x['obs'][0][:13],r[k]['obs'][0][:13]))<1e-7 for x in r[k:k+6])
plans=T.tensor([[.53,0,0],[.65,-.28,0],[.65,.28,0],[.65,0,6],[.95,-.28,6],[.95,.28,6]])
cut=288
s=T.tensor([x['obs'][0][:13]+[0.]*10+x['goal'] for x in r])
mu=s[:cut].mean(0);sd=s[:cut].std(0).clamp_min(.0001)
def encode(x):return ((x-mu)/sd).clamp(-4,4)
z=T.nn.functional.pad(encode(s),(0,7))
a=(plans-plans.mean(0))/plans.std(0)
a=T.cat([a.repeat(68,1)[:,None].expand(-1,2,-1),T.tensor([0.,1.])[None,:,None].expand(408,-1,-1)],2)
mid=encode(T.tensor([x['obs'][-1]+x['goal'] for x in r]))
out=T.tensor([[float(x['passed']),float(x['reason']=='penetration limit'),min(x['max_overlap_mm'],1.),min(x['max_relative_slip_mm']/6,2.),min(x.get('placement_error_mm',66)/33,2.),x['opposed_ms']/1000,x['supporting_hand_ms']/1000] for x in r])
model=FastWorldModel(32,4,1,2,16,64,2,64,2,16,0.,64)
opt=T.optim.AdamW(model.parameters(),lr=.002)
for epoch in range(60):
    for ids in T.randperm(cut).split(72):
        p=model(z[ids],a[ids])
        m=(p[:,0,:25]-mid[ids]).square().mean()
        f=p[:,1,:7]
        loss=.2*m+T.nn.functional.binary_cross_entropy_with_logits(f[:,:2],out[ids,:2])+.3*(f[:,2:]-out[ids,2:]).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    if epoch%10==0 or epoch==59:print('epoch',epoch+1,'last batch loss',round(loss.item(),4))
T.save(dict(weights=model.state_dict(),mean=mu,std=sd,plans=plans),'fast_hand.pt')
model.eval()
with T.no_grad():
    pred=model(z[cut:],a[cut:],last_only=True).reshape(20,6,32)[:,:,:2].sigmoid()
pick=(pred[:,:,0]-pred[:,:,1]).argmax(1).tolist()
best=int(out[:cut,0].view(-1,6).sum(0).argmax())
def group(js):return [r[cut+i*6+j] for i,j in enumerate(js)]
selected=group(pick)
for title,rows in [('baseline',group([0]*20)),('train best fixed '+str(best),group([best]*20)),('Fast-JEPA',selected)]:
    print(title,'pass',sum(x['passed'] for x in rows),'/20; overlap violations',sum(x['reason']=='penetration limit' for x in rows))
with open('results.csv','w') as f:
    w=csv.writer(f);w.writerow(['scene','plan','chosen','pred_pass','pred_overlap_violation','pass','reason','overlap_mm','slip_mm'])
    for n,x in enumerate(r[cut:]):
        i,j=divmod(n,6);w.writerow([x['i'],j,j==pick[i],*pred[i,j].tolist(),x['passed'],x['reason'],x['max_overlap_mm'],x['max_relative_slip_mm']])
examples=[]
for ok in [True,False]:
    examples.extend([[x['i'],x['j']] for x in selected if x['passed']==ok][:2])
json.dump(examples,open('examples.json','w'))
