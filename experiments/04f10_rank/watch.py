"""Read-only viewer. Shows recorded MuJoCo states, never invokes a model."""
from pathlib import Path
import tkinter as tk
from tkinter import ttk
import json
root=tk.Tk();root.title('4F-10   ·   JEPA 世界模型    /    MuJoCo 孪生对照')
root.geometry('1050x752+160+80')
c=tk.Canvas(root,width=1050,height=752,bg='#f1f6f9',highlightthickness=0);c.pack()
nav='#12364e';teal='#007b71';orange='#c55124';blue='#376b9f';gray='#48647b'
def tx(x,y,s,sz=11,col=nav,weight='normal'):
    c.create_text(x,y,text=s,font=('Noto Sans CJK SC',sz,weight),anchor='w',fill=col,tags='scene')
def rect(x,y,w,h,clr):c.create_rectangle(x,y,x+w,y+h,fill=clr,outline='',tags='scene')
def combo(x,w,values,idx=0):
    z=ttk.Combobox(c,width=w,values=values,state='readonly');z.place(x=x,y=157);z.current(idx);return z
case=combo(36,18,['等待首组仿真']);model=combo(316,14,['GRU-JEPA','GRU','MLP-JEPA','MLP','10NN'])
seed=combo(528,11,['种子 2701','种子 2702','种子 2703'])
rep=combo(714,9,['测量 '+str(i) for i in range(1,9)])
time=tk.Scale(c,from_=0,to=160,showvalue=False,orient='horizontal',bg='white',highlightthickness=0)
time.place(x=140,y=416,width=825)
playing=True
def toggle():
    global playing
    playing=not playing;btn.configure(text='暂停' if playing else '播放')
btn=ttk.Button(c,text='暂停',command=toggle,width=8);btn.place(x=901,y=155)
time.bind('<ButtonPress-1>',lambda _:toggle() if playing else None)
def read(f):
    p=Path('live/'+f+'.json')
    return json.loads(p.read_text()) if p.exists() else {}
frames=[];answers={};state={};cycle=0
def loop():
    global frames,answers,state,cycle
    cycle+=1
    if cycle%16==1:
        state=read('progress') or state
        other=read('model')
        if other and state.get('phase')=='infer':state['detail']=other.get('text','')
        new=read('samples')
        if new and len(new)!=len(frames):
            idx=max(0,case.current());frames=new
            case.configure(values=[str(i+1)+'  ·  '+str(v['limit'])+' mm / '+str(v['force'])+' N' for i,v in enumerate(new)])
            case.current(idx)
        if not answers:answers=read('answers')
    c.delete('scene')
    rect(0,0,1050,87,nav);tx(30,26,'4F-10   /   相对物理排序与绝对余量预测',17,'white','bold')
    tx(30,61,state.get('label','正在锁定新场景、模型与线性探针参数'),12,'#a9ece3')
    rect(0,84,1050,4,'#cedee6');rect(0,84,1050*state.get('pct',0),4,'#0dbaa2')
    tx(32,112,state.get('detail','独立开发组   ·   同一历史、同一外力、同一限位   ·   模型与探针全程冻结'),11,gray)
    rect(18,137,1014,327,'white')
    if frames:
        k=case.current();v=frames[k];lim=v['limit'];s=seed.current();b=rep.current();m=model.get()
        if playing:time.set((time.get()+1)%197 if time.get()<160 else 0)
        t=time.get()
        tx(36,210,f"组 {v['g']+1}    ·    轻滑块位置回放     /     橙色表示已触限     /     虚线为行程上限     /     每帧 1 ms",11,gray)
        x=lambda r:140+705*r/(lim+6)
        for w in range(2):
            y=269+78*w;first=v['first'][w];hit=first and first<=t;pos=v['pos'][w][t]
            tx(38,y,'世界 '+'AB'[w],13,nav,'bold')
            rect(140,y-2,x(lim)-140,4,'#d5e3ea')
            rect(x(pos)-8,y-10,16,20,orange if hit else [teal,blue][w])
            tx(858,y,f'{pos:.3f} mm',12,orange if hit else nav,'bold')
            tx(140,y+26,f"质量 {v['mass'][w]:.3f} kg     ·     首次触限 "+(str(first)+' ms' if first else '无'),10,gray)
        c.create_line(x(lim),231,x(lim),379,fill=orange,dash=(5,4),width=2,tags='scene')
        tx(40,426,f'{t} ms',12)
    else:tx(170,305,'等待第一对触限结果不同的孪生世界，数据写入后自动回放。',14)
    rect(18,479,1014,253,'white');tx(36,508,'终点对照    /    分类分数越高，越倾向于触限。余量为上限减终点位置。',12,nav,'bold')
    if answers and frames:
        p=answers[m][k][s][b]
        for j,nm in enumerate(['世界','真实余量','触限分数','判定','回归余量','原模型余量']):tx(45+j*158,550,nm,11,gray)
        for w in range(2):
            for j,txt in enumerate(['AB'[w],f"{lim-v['pos'][w][-1]:+.3f}",f'{p[w][0]:+.3f}','触限' if p[w][0]>=0 else '未触限',f'{p[w][1]:+.3f}',f'{p[w][2]:+.3f}']):
                tx(45+j*158,592+w*40,txt,12,teal if w==0 else blue)
        a,b0=[r[0] for r in p];good=(a>b0)==bool(v['first'][0]);correct=sum((r[0]>=0)==bool(t0) for r,t0 in zip(p,v['first']))
        tx(42,692,('分数相同' if abs(a-b0)<=1e-10 else '排序正确' if good else '排序错误')+f'    ·    逐例判对 {correct} / 2    ·    单位 mm    ·    回放为记录轨迹，分数和预测为终点结果',11,teal,'bold')
    else:tx(40,584,'仿真先生成物理真值。冻结模型与线性探针推理完成后，这里将自动显示预测。',12,gray)
    root.after(31,loop)
loop();root.mainloop()
