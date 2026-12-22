from train4 import *
from collections import Counter
def compare(a,b):
    return dict(wins=sum(not x['passed'] and y['passed'] for x,y in zip(a,b)),losses=sum(x['passed'] and not y['passed'] for x,y in zip(a,b)))
def loadnets():
    ck=t.load('v4.pt',weights_only=True)
    nets=[model() for _ in ck['weights']]
    for m,w in zip(nets,ck['weights']):m.load_state_dict(w)
    return nets
def fixed_choices():
    tr=dataset('train')[0]
    def quality(rows):
        ok,ov=metrics(rows)
        return ok,-ov,sum(x['reward'] for x in rows)
    return [max(range(6),key=lambda j:quality(tr[6*i+j::36])) for i in range(6)]
if __name__=='__main__':
    nets=loadnets()
    fixed=fixed_choices()
    print('Best fixed per shape',fixed)
    r,z,u=dataset('fresh')
    C=scenes('fresh')
    ref=read('reference',240)
    plan=predict(nets,z,u).argmax(1).tolist()
    groups={'PPO':ref[::2],'old_JEPA':ref[1::2],'expert':r[::6],'fixed':pick(r,[fixed[category(c[0])] for c in C]),'v4':pick(r,plan)}
    for name,g in groups.items():
        assert all(all(x[k]==y[k] for k in ('shape','spawn','target','rgb_mm','index')) for x,y in zip(r[::6],g))
        print(name,metrics(g),metrics([x for i,x in enumerate(g) if i%8<6]),metrics([x for i,x in enumerate(g) if i%8>=6]),compare(g,groups['v4']))
    print('V4 failure',Counter(x['reason'] for x in groups['v4']))
    print('oracle',sum(any(x['passed'] for x in r[i:i+6]) for i in range(0,len(r),6)))
    for i in range(8):print(tc.LABELS[i],[metrics(g[i::8])[0] for g in groups.values()])
    with open('paired.csv','w',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['case','shape','method','plan','passed','reason','overlap_mm','slip_mm','placement_error_mm','start_x','start_y','target_x','target_y'])
        for i in range(len(C)):
            for name,g in groups.items():
                x=g[i]
                w.writerow([i+1,x['shape'],name,x['plan'],int(x['passed']),x['reason'],x['max_overlap_mm'],x['max_relative_slip_mm'],x.get('placement_error_mm',''),*x['spawn'],*x['target']])
    Path('picked.json').write_text(json.dumps(groups))
