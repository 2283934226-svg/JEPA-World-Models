import json,csv
from pathlib import Path
import numpy as np
logs={f"{r['model']}_{r['seed']}_{r['arm']}":r['loss'] for r in json.loads(Path('audit.json').read_text())}
assert len(logs)==24
rows=list(csv.DictReader(open('seeds.csv')))
rows+= [dict(r,seed='avg') for r in csv.DictReader(open('summary.csv'))]
for row in rows:
    for k in list(row):
        if k not in ['model','condition','seed','domain','mag','cosine','L','hit','cos_mean','cos_active_mean']:del row[k]
d=json.dumps(dict(limits=[118,142,166,128,152,180],pos=np.load('example.npy').round(5).tolist(),f=np.load('../04f_probe/dev/obs.npz')['f'][0].tolist(),logs=logs,rows=rows),ensure_ascii=False)
Path('replay.html').write_text('''<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>4F-4 · 训练和限位回放</title>
<style>
*{box-sizing:border-box}body{max-width:1100px;background:#eef4f6;color:#15324a;font:16px/1.6 system-ui;margin:24px auto;padding:0 18px}section{background:white;border-radius:14px;padding:18px 25px;margin:18px 0}h1,h2,p{margin:4px 0 10px}h2{font-size:21px}p,small{color:#4b6275}button,select{padding:6px 13px;border-radius:7px;border:1px solid #a8bbc5;background:white;color:inherit;font:inherit}button{background:#126c6c;color:white;cursor:pointer}input{width:55%;vertical-align:middle;accent-color:#087f80}svg{display:block;width:100%;margin:10px auto}b{color:#00736d}table{width:100%;font-size:15px;border-collapse:collapse}td,th{text-align:right;padding:5px;border-bottom:1px solid #dfebec}td:first-child,th:first-child{text-align:left}.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.tag{letter-spacing:2px;font-size:12px;font-weight:bold;color:#00736d}
</style>
<div class="tag">JEPA WORLD MODELS　/　4F-4　·　开发集回放</div><h1>告诉模型机械限位，能选对外力吗？</h1>
<section><h2>01　训练过程与最终选力</h2>
<div class="row"><select id="model"><option>GRU-JEPA</option><option>GRU</option><option>MLP-JEPA</option><option>MLP</option></select><select id="seed"><option>2701</option><option>2702</option><option>2703</option></select><select id="obj"><option value="true">真实限位训练</option><option value="hidden">隐藏限位训练</option></select></div>
<svg viewBox="0 0 900 180" id="chart"></svg>
<div class="row"><button id="playtrain">回放训练</button><input id="ep" type="range" min="1" max="36" value="36"><small id="value"></small></div>
<p>上图为每轮归一化双端点训练均方误差，打乱限位只发生在评估时。下表使用第 36 轮权重，各方法共享同一组场景。</p>
<div class="row">评估范围<select id="domain"><option value="unseen">未见三档</option><option value="seen">已见三档</option><option value="interpolation">插值两档</option><option value="118">118 mm</option><option value="128">128 mm</option><option value="142">142 mm</option><option value="152">152 mm</option><option value="166">166 mm</option><option value="180">180 mm</option></select><select id="cond"><option value="real">真实限位</option><option value="hidden">隐藏限位</option><option value="shuffled">打乱限位</option></select><select id="avg"><option value="avg">三种子均值</option><option value="single">上方单种子</option></select></div>
<div style="overflow:auto"><table><thead><tr><th>模型</th><th>损失 mm ↓</th><th>命中率</th><th>幅度比</th><th>余弦中位数</th><th>平均余弦</th><th>触限平均余弦</th></tr></thead><tbody id="results"></tbody></table></div>
<small>幅度比和余弦越接近 1 越好。幅度比和余弦中位数先按种子各自取中位数。10NN 使用相同测量噪声。训练限位 118、142、166 mm，插值 128、152 mm，外推 180 mm。</small></section>
<section><h2>02　改变机械限位，观察同一动作</h2>
<div class="row"><b>开发组 0</b><select id="world"><option>世界 A</option><option selected>世界 B</option></select><select id="force"></select><select id="limA"></select>对比<select id="limB"></select><span style="color:#008378">● 轻块</span><span style="color:#d77531">● 重块</span></div>
<svg viewBox="0 0 900 225" id="tracks"></svg>
<div class="row"><button id="play">暂停</button><input id="ms" type="range" min="1" max="160" value="1"><small id="at"></small></div>
<p id="final"></p><small>同一快照复位后执行 160 ms。红线为各自的限位。位置按 1 ms 采样并慢放，两滑块分轨显示。以上均为开发集真实物理轨迹。</small></section>
<script>
const D=DATA,el=id=>document.getElementById(id),line=(x,y,u,v,col,w=1)=>`<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="${col}" stroke-width="${w}"/>`,txt=(x,y,s)=>`<text x="${x}" y="${y}" font-size="14" fill="#183550">${s}</text>`;
let train=false,anim=true;
function plot(){
 let m=el('model').value,s=el('seed').value,k=el('obj').value,q=+el('ep').value,a=D.logs[m+'_'+s+'_'+k].map(v=>v[0]),top=Math.max(...a),bot=Math.min(...a),X=j=>100+j*21.6,Y=v=>141-121*(v-bot)/(top-bot);
 let h='';for(let i=0;i<=3;i++){let y=20+i*121/3;h+=line(100,y,860,y,'#d2e0e6')+txt(8,y+5,(top-(top-bot)*i/3).toFixed(5))}
 for(let j=0;j<36;j++) {if(j>0&&j<q)h+=line(X(j-1),Y(a[j-1]),X(j),Y(a[j]),'#008378',3);if(j===0||(j+1)%5===0||j===35)h+=txt(X(j)-5,166,j+1)}
 el('chart').innerHTML=h+`<circle cx="${X(q-1)}" cy="${Y(a[q-1])}" r="5" fill="#e37b35"/>`;
 el('value').textContent='第 '+q+' 轮　'+a[q-1].toFixed(6);
 const sub=el('avg').value==='avg'?'avg':s;
 el('results').innerHTML=D.rows.filter(r=>r.seed===sub&&r.domain===el('domain').value&&r.condition===el('cond').value).map(r=>`<tr style="color:${r.model===m?'#00736d':'inherit'}"><td>${r.model}</td><td>${(+r.L).toFixed(4)}</td><td>${(100*r.hit).toFixed(2)}%</td><td>${(+r.mag).toFixed(4)}</td><td>${(+r.cosine).toFixed(4)}</td><td>${(+r.cos_mean).toFixed(4)}</td><td>${(+r.cos_active_mean).toFixed(4)}</td></tr>`).join('')
}
for(let [id,n] of [['limA',0],['limB',3]]) el(id).innerHTML=D.limits.map((x,i)=>`<option ${i===n?'selected':''}>${x} mm</option>`).join('')
el('force').innerHTML=D.f.map((v,i)=>`<option ${i===8?'selected':''}>${v.toFixed(i===9?3:1)} N</option>`).join('');
function draw(){
 let j=+el('ms').value-1,w=el('world').selectedIndex*2,f=el('force').selectedIndex,X=x=>110+(x-60)*4.9,h='',g=[];
 for(let q=60;q<=180;q+=20)h+=txt(X(q)-8,18,q);
 let loc=[el('limA').selectedIndex,el('limB').selectedIndex];loc.forEach((l,i)=>{let t=D.pos[l],y=74+98*i,a=t[w][f],b=t[w+1][f];h+=txt(7,y+5,D.limits[l]+' mm');
 [a,b].forEach((p,z)=>{let u=y-16+32*z,color=z?'#d77531':'#008378';h+=line(110,u,710,u,'#d2e0e6',3)+line(X(p[j])-6,u,X(p[j])+6,u,color,13)+txt(727,u+5,p[j].toFixed(3)+' mm')});
 h+=line(X(D.limits[l]),y-35,X(D.limits[l]),y+35,'#bf3c38',2);
 g.push(Math.abs(a[159]-b[159]).toFixed(3))
 });
 el('tracks').innerHTML=h;el('at').textContent=(j+1)+' / 160 ms';el('final').textContent='最终间距　'+loc.map((v,i)=>D.limits[v]+' mm 限位下为 '+g[i]+' mm').join('，')
}
for(let id of ['model','seed','obj','ep','domain','avg','cond'])el(id).oninput=plot;
el('limA').oninput=el('limB').oninput=el('force').oninput=el('world').oninput=draw;
function state(){el('play').textContent=anim?'暂停':'继续';el('playtrain').textContent=train?'暂停训练回放':'回放训练'}
el('play').onclick=()=>{anim=!anim;state()};el('ms').oninput=()=>{anim=false;state();draw()};
el('playtrain').onclick=()=>{train=!train;if(train&&+el('ep').value===36)el('ep').value=1;state();plot()};
setInterval(()=>{if(anim){el('ms').value=+el('ms').value%160+1;draw()}},50);
setInterval(()=>{if(train){el('ep').value=+el('ep').value+1;plot();if(+el('ep').value>=36){train=false;state()}}},250);
plot();draw();
</script></html>'''.replace('DATA',d))
