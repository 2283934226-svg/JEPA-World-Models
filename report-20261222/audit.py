import json,csv,pathlib,collections,statistics as st
from pathlib import Path
root=Path('../hand-test')
early=Path('/home/user/mujoco/OmniHand/reports/2026-12-21')
def read(file):return [json.loads(x) for x in (root/file).read_text().splitlines()]
def write(file,data):
 with open(file+'.csv','w',encoding='utf-8-sig') as f:csv.writer(f).writerows(data)
old=list(csv.DictReader(open(early/'paired-180.csv',encoding='utf-8-sig')))
print(collections.Counter((r['物体'],r['原版_成功'],r['新版_成功']) for r in old))
print(collections.Counter((r['物体'],r['新版_判定']) for r in old))
out=[['组别','场景','质量_g','方案','基线通过','模型通过','有可行候选','模型原因','重叠_mm','滑移_mm','基线原因','最深接触','基线仿真_ms','模型仿真_ms']]
summary=[['组别','场景数','基线通过','策略通过','可行场景','挽回','新增失败','基线超限','策略超限','策略通过率','净变化_百分点']]
for name,d,fn,file,k in [('V1','','results','trials',6),('V2A','v2/','results','test',5),('V2B','v2/','confirmation','confirm',5),('V3','v3/','results','test',5)]:
 raw=read(d+file+'.jsonl')
 if name=='V1':raw=raw[288:]
 rows=list(csv.DictReader(open(root/(d+fn+'.csv'))))
 assert len(rows)==len(raw)
 n=len(rows)//k
 a=[]
 for i in range(0,len(rows),k):
  g=raw[i:i+k];b=g[0];sel=[j for j in range(k) if rows[i+j].get('chosen',rows[i+j].get('selected')) in ('1','True')]
  assert len(sel)==1
  j=sel[0];p=g[j]
  for l,z in enumerate(g):
   rr=rows[i+l]
   assert rr['reason']==z['reason'] and int(rr['scene'])==z.get('id',z.get('i')) and int(rr.get('plan',rr.get('action')))==l
   assert all(z[s]==b[s] for s in ['target','spawn','mass_g'])
  out.append([name,rows[i]['scene'],b['mass_g'],j,int(b['passed']),int(p['passed']),int(any(x['passed'] for x in g)),p['reason'],p['max_overlap_mm'],p['max_relative_slip_mm'],b['reason'],p.get('collision',''),b.get('elapsed',''),p.get('elapsed','')])
  a.append(out[-1])
 u,v,h=[sum(r[j] for r in a) for j in [4,5,6]]
 summary.append([name,n,u,v,h,sum(r[5]>r[4] for r in a),sum(r[5]<r[4] for r in a),sum(r[10]=='penetration limit' for r in a),sum(r[7]=='penetration limit' for r in a),round(100*v/n,2),round(100*(v-u)/n,2)])
 print(summary[-1],collections.Counter(r[7] for r in a))
 if name=='V3':
  print('paired duration',[(r[12],r[13]) for r in a if r[4] and r[5]])
  print('online',collections.Counter((x['reason']==y['reason'],x['a']==y['a']) for x,y in zip(read('v3/online.jsonl'),read('v3/chosen.jsonl'))))
  print('sim',[(m,st.median([r[l] for r in a if r[m]])) for m,l in [(4,12),(5,13)]])
write('paired',out);write('summary',summary)
