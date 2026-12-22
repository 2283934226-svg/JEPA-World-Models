import model as m
from model import *
from collections import Counter
ck=t.load('ranked.pt',weights_only=True)
m.ss,m.sa,m.so=ck['stats']
nets=[network() for _ in ck['weights']]
for net,w in zip(nets,ck['weights']):net.load_state_dict(w)
print('配对模型冻结轮次',ck['epoch'])
test=load('confirm',60)
sc=scores(nets,states(test))
pick=sc.argmax(1).tolist()
chosen=[test[i*K+j] for i,j in enumerate(pick)]
with open('confirmation.csv','w') as f:
    w=csv.writer(f);w.writerow(['scene','mass_g','action','score','selected','passed','reason','overlap_mm','slip_mm','collision'])
    for i,x in enumerate(test):
        q,j=divmod(i,K)
        w.writerow([q,x['mass_g'],j,float(sc[q,j]),int(j==pick[q]),int(x['passed']),x['reason'],x['max_overlap_mm'],x['max_relative_slip_mm'],x['collision']])
print('新场景 60 组，原版与排序版 [成功数，超限数]',evaluate(test,[0]*60),evaluate(test,pick))
print('动作分布',Counter(pick),'配对',Counter((x['passed'],y['passed']) for x,y in zip(test[::K],chosen)))
print('至少一种可行',sum(any(x['passed'] for x in test[j:j+K]) for j in range(0,len(test),K)))
print('失败类别',Counter(x['reason'] for x in chosen))
Path('ranked.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in chosen))
