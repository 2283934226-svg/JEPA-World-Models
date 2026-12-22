from evaluate import *
while not Path('picked.json').exists():time.sleep(1)
g=json.loads(Path('picked.json').read_text())
ck=t.load('terminal.pt',weights_only=True)
nets=[model() for _ in ck['weights']]
for m,w in zip(nets,ck['weights']):m.load_state_dict(w)
r,z,u=dataset('fresh')
raw=pick(r,predict(nets,z,u).argmax(1).tolist())
g['terminal']=raw
live=read('online',120)
print('Live',metrics(live),'identical decisions',sum(x['plan']==y['plan'] for x,y in zip(live,g['v4'])),'identical verdict',sum(x['reason']==y['reason'] for x,y in zip(live,g['v4'])))
print('No intermediate loss',metrics(raw),'selected epoch',ck['epoch'],compare(raw,g['v4']))
with open('scores.csv','w',encoding='utf-8-sig') as f:
    w=csv.writer(f);w.writerow(['method','success','total','overlap_violations','seen_90','held_out_30','v4_wins','v4_losses',*tc.LABELS])
    for name,v in g.items():
        ok,over=metrics(v)
        diff=compare(v,g['v4'])
        w.writerow([name,ok,len(v),over,sum(x['passed'] for i,x in enumerate(v) if i%8<6),sum(x['passed'] for i,x in enumerate(v) if i%8>=6),diff['wins'],diff['losses'],*[metrics(v[i::8])[0] for i in range(8)]])
with open('cases.csv','w',encoding='utf-8-sig') as f:
    w=csv.writer(f);w.writerow(['id','shape','method','action_index','pass','reason','overlap_mm','slip_mm','error_mm'])
    for i in range(120):
        for name,v in g.items():
            x=v[i];w.writerow([i+1,x['shape'],name,x['plan'],int(x['passed']),x['reason'],x['max_overlap_mm'],x['max_relative_slip_mm'],x.get('placement_error_mm','')])
