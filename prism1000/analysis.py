from pathlib import Path
import numpy as np,json,csv,collections,math
P=json.load(open('plan.json'));data={}
assert len(set(tuple(x['start']+x['goal']+[x['yaw']]) for x in P['cases']))==1000
fields='ok reason action delay peak slip error time peakN airborne_ms opposed_ms supporting_hand_ms external_support_ms'.split()
for k in ['MLP','JEPA']:
 a=data[k]=[json.load(open(f'{k}/{i:03}.json')) for i in range(1000)]
 assert all(r['id']==i and r['name']=='multi_'+k+'_2701' and r['shape']=='irregular9' and bool(r['ok'])==(r['reason']=='verified') for i,r in enumerate(a))
 assert len(set(r['start_hash'][-1] for r in a))==1000
 print(k,collections.Counter(r['reason'] for r in a),collections.Counter(r['delay'] for r in a))
 for v in ['peak','slip','error','time','peakN']:
    x=[r[v] for r in a if r[v]!=None]
    print(v,len(x),np.mean(x),max(x))
pairs=list(zip(*data.values()))
assert all(all(a[f]==b[f] for f in ['start_hash','pose_sha']) and a['steps'][0]==b['steps'][0] for a,b in pairs)
mismatches=[i for i,(a,b) in enumerate(pairs) if a['rgb_sha']!=b['rgb_sha']]
print("raw RGB mismatches",mismatches)
matched=[]
for i in mismatches:
 if not Path(f'camera/{i:03}.json').exists():continue
 matched.append(i)
 check=json.load(open(f"camera/{i:03}.json"))
 assert check["hashes"]==[x["rgb_sha"] for x in pairs[i]]
 assert all(check[k][0]==check[k][1] for k in ('pickup','goal'))
print('MLP JEPA' ,collections.Counter((a['ok'],b['ok']) for a,b in pairs))
with open('pairs.csv','w') as f:
 w=csv.writer(f);w.writerow(['id','spawn_x_m','spawn_y_m','goal_x_m','goal_y_m','yaw_rad']+[k+'_'+v for k in data for v in fields])
 for c,pair in zip(P['cases'],pairs):w.writerow([c['id'],*c['start'],*c['goal'],c['yaw']]+[a[v] for a in pair for v in fields])
assert len({r['pose_sha'] for a in data.values() for r in a})==1
assert all(r['j']==P['pose'] and len(r['start_hash'])==2 and r['started'] for a in data.values() for r in a)
assert all(r['external_support_ms']==0 and r['airborne_ms']>=880 and r['peak']<=.5 and r['error']<33 and r['slip']<=6 for a in data.values() for r in a if r['ok'])
counts=collections.Counter((a['ok'],b['ok']) for a,b in pairs)
d=counts[(1,0)]+counts[(0,1)]
p=min(1.,2*sum(math.comb(d,i) for i in range(min(counts[(1,0)],counts[(0,1)])+1))/2**d)
print('exact McNemar p',p,'discordant',d)
def wilson(k,n):
 z=1.95996398454;ph=k/n
 return [100*(ph+z*z/2/n+v*z*math.sqrt(ph*(1-ph)/n+z*z/4/n/n))/(1+z*z/n) for v in (-1,1)]
lines=['# OmniHand 3 九棱柱｜1,000 对新场景','',
'每组 1,000 次。物体为同一不规则九棱柱，外形 44.76 × 47.35 × 56.60 mm，质量 95 g，滑动摩擦系数 0.85，初始抓姿编号 3，冻结权重种子 2701。两套系统独立进程，每场重新建立 MuJoCo 环境、控制器状态和历史。使用旧实验的物体几何、动作库、规则和模型，未用旧分数做决策或合并统计。','',
f'新场景随机种子 {P["seed"]}。物体初始 x、y 在 ±5.5 mm 内均匀抽取，朝向在 ±180° 内均匀抽取。目标 x 范围 −16 至 56 mm，y 范围 95 至 145 mm。与上一轮 100 个场景无重复。逐对核对两次初始化状态、抓姿摘要和第一段接触观测。原始图像摘要有 {len(mismatches)} 对不同，其中 {len(matched)} 对通过相机独立重渲染匹配两个原摘要，确认抓取点与目标坐标相同，其他未匹配的不能保证像素差异无影响。详情见 camera 文件夹。保留全部原始试验，未重试抓取。','',
'## 完整抓放','',
'|系统|成功|成功率及 Wilson 95% 区间|立即起抬 / 等80 / 等160 ms|',
'|---|---:|---:|---:|']
for m,a in data.items():
 k=sum(r['ok'] for r in a);lo,hi=wilson(k,len(a));q=collections.Counter(r['delay'] for r in a)
 lines.append(f'|{m}|{k}/1000|{k/10:.1f}%（{lo:.2f}%–{hi:.2f}%）|{q[0]} / {q[80]} / {q[160]}|')
 print(m,'success CI',lo,hi,'contact',min(r['airborne_ms'] for r in a),max(r['external_support_ms'] for r in a))
lines+=['',f'共同成功 {counts[1,1]} 对，只有 MLP 成功 {counts[1,0]} 对，只有 JEPA 成功 {counts[0,1]} 对，共同失败 {counts[0,0]} 对。',('没有结果不一致的配对，无法用成功率区分两套控制器。' if not d else f'配对 McNemar 双侧精确检验 p = {p:.5f}。'),'','## 共同成功回合的均值及配对差','',
'|指标|MLP|JEPA|JEPA − MLP|95% 区间|','|---|---:|---:|---:|---:|']
rng=np.random.default_rng(1904)
for v,label in [('slip','最大相对滑移 mm'),('peak','最大重叠 mm'),('error','落点误差 mm'),('time','仿真耗时 s'),('peakN','峰值接触力 N')]:
 x=np.array([[a[v],b[v]] for a,b in pairs if a['ok'] and b['ok']])
 diff=x[:,1]-x[:,0]
 lo,hi=np.quantile(np.concatenate([rng.choice(diff,(500,len(diff))).mean(1) for z in range(20)]),[.025,.975])
 print(v,len(diff),diff.mean(),lo,hi)
 lines.append(f'|{label}|{x[:,0].mean():.5f}|{x[:,1].mean():.5f}|{diff.mean():+.5f}|[{lo:+.5f}, {hi:+.5f}]|')
lines+=['','连续指标区间按场景成对重采样 10,000 次，属探索性分析，未校正多重比较。滑移为腾空时物体相对手腕的最大位移，包含滚动。峰值力是监控阶段接触法向力之和的峰值。耗时为仿真时间，未计入真实部署延迟。','','成功要求满足原 contact7 持握、对握、搬运、落稳与释放判据，重叠不超过 0.5 mm、相对滑移不超过 6 mm、放置误差小于 33 mm。峰值力不属于本次成功阈值。','','本次只衡量固定物体和训练种子下的位姿扰动。两组使用各自的预测器、IDM、起抬门控及共同的规则，因此差异不能单独归因于 JEPA，也不能推断对新物体或实机的表现。','','## 文件','','pairs.csv 每行一对，位置单位 m，朝向 rad，delay 单位 ms。MLP 与 JEPA 子目录为逐次原始结果。plan.json 含冻结几何、场景、评测代码和权重摘要。运行 analysis.py 可从本目录重算统计；重跑仿真还需本机 lift_gate、hand-test 环境与资产。']
Path('README.md').write_text('\n'.join(lines)+'\n')

subset=[(a,b) for a,b in pairs if a['rgb_sha']==b['rgb_sha']]
lines+=['','## 敏感性分析','',f'原图摘要不同的编号为 {mismatches}，相机复核成功的编号为 {matched}。只计图像逐字节一致的 {len(subset)} 对，MLP 成功 {sum(a["ok"] for a,b in subset)} 次，JEPA 成功 {sum(b["ok"] for a,b in subset)} 次。下列均差为共同成功场景的 JEPA 减 MLP。','']
for key in ['slip','peak','error','time','peakN']:
 lines.append(f'- {key}  {np.mean([b[key]-a[key] for a,b in subset if a["ok"] and b["ok"]]):+.5f}')
lines+=['','## 未通过的回合','']
for method,rows in data.items():
 for r in rows:
    if not r['ok']:
        lines.append(f"- {method} #{r['id']} · {r['reason']} {r['phase']} {r['hit']}，最大重叠 {r['peak']} mm，滑移 {r['slip']} mm，落点误差 {r['error']} mm（None 表示提前终止）。")
Path('README.md').write_text('\n'.join(lines)+'\n')
