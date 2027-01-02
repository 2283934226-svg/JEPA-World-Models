"""Live monitor for recorded trajectories. All inputs are read-only."""
import tkinter as tk
from tkinter import ttk
import json
from pathlib import Path
root=tk.Tk();root.title('4F-12   /   孪生世界选力实验    ·    MuJoCo')
c=tk.Canvas(root,width=1030,height=710,bg='#f0f5fa',highlightthickness=0);c.pack()
nav='#10354e';teal='#007d72';blue='#336db1';orange='#bd4b23';gray='#516b80'
def tx(x,y,s,size=11,color=nav,bold=False):
    c.create_text(x,y,text=s,font=('Noto Sans CJK SC',size,'bold' if bold else 'normal'),anchor='w',fill=color,tags='scene')
def rect(x,y,w,h,col):c.create_rectangle(x,y,x+w,y+h,fill=col,outline='',tags='scene')
def box(x,w,items):
    el=ttk.Combobox(c,width=w,values=items,state='readonly');el.place(x=x,y=133);el.current(0);return el
case=box(28,26,['等待轨迹']);method=box(316,15,['GRU-JEPA','GRU','MLP-JEPA','MLP','10NN'])
seed=box(532,11,['种子 '+str(i) for i in [2701,2702,2703]])
draw=box(716,9,['测量 '+str(i) for i in range(1,9)])
slider=tk.Scale(c,from_=0,to=160,showvalue=False,orient='horizontal',highlightthickness=0)
slider.place(x=115,y=435,width=868)
playing=True
def toggle():
    global playing
    playing=not playing;btn.configure(text='暂停' if playing else '播放')
btn=ttk.Button(c,text='暂停',command=toggle,width=8);btn.place(x=910,y=130)
slider.bind('<ButtonPress-1>',lambda _:toggle() if playing else None)
def read(key):
    p=Path('live',key+'.json')
    return json.loads(p.read_text()) if p.exists() else {}
samples=[];answers={};frame=0;status={}
def loop():
    global samples,answers,frame,status
    if frame%15==0:
        status=read('progress')
        if status.get('phase')=='infer':status.update(read('model'))
        if len(samples)<6:
            arr=read('samples')
            if arr and len(samples)!=len(arr):
                idx=case.current();samples=arr
                case.configure(values=[f"组 {v['g']+1}   /   {v['level']} mm" for v in arr]);case.current(max(0,idx))
        if not answers:answers=read('answers')
    frame+=1;c.delete('scene')
    rect(0,0,1030,78,nav);tx(26,23,'4F-12    /    轻块何时触限，最优外力何时翻转？',16,'white',True)
    tx(28,57,status.get('label','正在准备独立场景'),11,'#b6e8e0')
    rect(0,77,1030*status.get('pct',0),4,'#05b09d')
    tx(28,101,status.get('text',status.get('detail','模型与原探针已冻结，等待首个仿真样本')),11,gray)
    rect(17,176,996,300,'white');rect(17,490,996,202,'white')
    if samples:
        if playing:slider.set((slider.get()+1)%161)
        t=slider.get();idx=case.current();a=samples[idx];lim=a['level']
        tx(36,200,'轻块 ■   重块 ●    /    橙色表示已触限    /    虚线为行程上限    /    右侧为间距与轻块首次触限',11,gray)
        x=lambda v:145+590*(v-a['pos'][0][0][0][0])/(lim+3-a['pos'][0][0][0][0])
        for i in range(4):
            w,k=divmod(i,2);y=243+i*47
            tx(36,y,f"{'AB'[w]}   ·   {4.5+.5*k:.1f} N",11,nav,True)
            p=[v[t] for v in a['pos'][w][k]]
            rect(145,y-2,x(lim)-145,4,'#d6e2ec')
            for j,v in enumerate(p):
                h=a['first'][w][k][j];col=orange if 0<h<=t else [teal,blue][j]
                if j:c.create_oval(x(v)-7,y+1,x(v)+7,y+15,outline='',fill=col,tags='scene')
                else:rect(x(v)-7,y-15,14,14,col)
            tx(756,y,f'{abs(p[0]-p[1]):.3f} mm',11,nav,True)
            h=a['first'][w][k][0]
            tx(888,y,f'{h} ms' if h else '未触限',11,orange if h and t>=h else gray)
        c.create_line(x(lim),221,x(lim),407,dash=(4,3),fill=orange,tags='scene')
        tx(36,445,f'{t} ms')
        tx(36,517,'间距增量 Δ   =   5 N 间距 − 4.5 N 间距     ·     正值选 5 N，负值选 4.5 N',12,nav,True)
        for i,label in enumerate(['世界','当前 Δ','终点 Δ','原头终点 Δ','探针首触 5 N','真实首触 5 N']):tx(40+155*i,553,label,11,gray)
        p=answers[method.get()][idx][seed.current()][draw.current()] if answers else None
        for w,d in enumerate(a['delta']):
            gaps=[abs(l[t]-r[t]) for l,r in a['pos'][w]]
            row=['AB'[w],f'{gaps[1]-gaps[0]:+.3f}',f'{d:+.3f}']
            h=a['first'][w][1][0]
            if p:
                pred,score,time=p[w];row.extend([f'{pred:+.3f}',f'{time:.1f} ms' if score>=0 else '预测未触限',f'{h} ms' if h else '未触限'])
            for i,v in enumerate(row):tx(40+155*i,589+w*36,v,11,teal if w==0 else blue,True)
        w=int(a['delta'][1]<0)
        ds=[abs(l-r)-abs(x-y) for l,r,x,y in zip(*a['pos'][w][1],*a['pos'][w][0])]
        tau=max(i for i,v in enumerate(ds) if v>=-.1)+1
        h=a['first'][w][1][0]
        tx(40,665,f"世界 {'AB'[w]}    /    5 N 轻块首次触限 {h} ms    ·    4.5 N 持续领先超过 0.10 mm 从 {tau} ms 开始    ·    每帧 1 ms",11,nav)
    root.after(42 if playing else 100,loop)
loop();root.mainloop()
