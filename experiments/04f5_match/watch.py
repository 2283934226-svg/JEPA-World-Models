import tkinter as tk, json,time
from pathlib import Path
from tkinter import ttk
R=tk.Tk();R.title('4F-5  |  JEPA  ·  触限与反转配对实验');R.geometry('1110x790+300+50')
c=tk.Canvas(R,bg='#f4f8fc',highlightthickness=0);c.pack(fill='both',expand=True)
def label(x,y,s,size=13,fg='#183550',bold=False):
    c.create_text(x,y,text=s,font=('Noto Sans CJK SC',size,'bold' if bold else 'normal'),fill=fg,anchor='w')
def rec(a,b,d,e,col):c.create_rectangle(a,b,d,e,fill=col,outline='')
def read(name):
    p=Path("live/"+name+'.json')
    return json.loads(p.read_text()) if p.exists() else {}
s=tk.Scale(R,from_=0,to=159,orient=tk.HORIZONTAL,showvalue=False,highlightthickness=0,bg='#f4f8fc')
s.place(x=260,y=687,width=580)
playing=True
def toggle():
    global playing
    playing=not playing;btn.config(text='暂停回放' if playing else '继续回放')
btn=ttk.Button(R,text='暂停回放',command=toggle);btn.place(x=890,y=686,width=110)
limits=[118,128,152,180]
combo=ttk.Combobox(R,state='readonly',values=[f'{v} mm' for v in limits],width=11)
combo.current(3);combo.place(x=720,y=395)
force=ttk.Combobox(R,state='readonly',values=[f'{1+j*.5:g} N' for j in range(9)],width=10)
force.current(8);force.place(x=910,y=395)
sample=None
def draw():
    global sample
    c.delete('all')
    rec(0,0,1600,97,'#112e49')
    label(33,29,'4F-5    /    JEPA     •     WORLD MODELS                                 MuJoCo    /    物理边界与动作效应',13,'#7ed9da',1)
    label(33,67,Path('live/phase').read_text().strip(),16,'white',1)
    a=read('status')
    label(35,125,'MuJoCo 复算',13,bold=1)
    n=a.get('n',0)
    rec(210,120,825,132,'#d9e6f0')
    if n:rec(210,120,210+615*n/3200,132,'#0e8076')
    label(840,124,f'{n} / 3200 组',12)
    for i,title in enumerate(['限位','未触限  ·  未反转','未触限  ·  反转','触限  ·  未反转','触限  ·  反转']):
        label([40,190,440,660,900][i],166,title,12,bold=True)
    for i,l in enumerate([128,152,180]):
        y=208+41*i;rec(32,y-16,1068,y+16,'#ffffff')
        label(40,y,f'{l} mm',13)
        for j,num in enumerate(a.get('counts',[[0]*4]*3)[i]):
            label([257,492,707,944][j],y,str(num),13,'#00796b' if j>1 else '#234768',1)
    label(38,330,a.get('caption','等待新样本。各行计数来自物理结果，不读取模型评分。'),11)
    label(38,370,read('model').get('text','沿用 4F-4 冻结权重    /    2701    2702    2703'),12,'#00796b',1)
    label(36,411,'新样本配对轨迹    ·    与 118 mm 基准比较',14,bold=1)
    if sample is None and Path('live/sample.json').exists():sample=read('sample')
    if sample is not None:
        if playing:s.set((s.get()+1)%160)
        k=s.get();idx=combo.current()
        for i,l in enumerate([idx,0 if idx!=0 else 3]):
            y=490+i*109;label(36,y,f'{limits[l]} mm',13,bold=1)
            def X(a):return 160+(a+10)*3.48
            for a in range(0,211,30):label(X(a)-9,y-34,str(a),9)
            for j,col in enumerate(['#008378','#dd7337']):
                yy=y-11+j*22
                p=sample['pos'][l][j][force.current()][k];x=X(p)
                rec(160,yy-1,940,yy+1,'#d0dce5');rec(x-6,yy-6,x+6,yy+6,col)
                label(951,yy,f'{p:.2f}',10,col)
            c.create_line(X(limits[l]),y-27,X(limits[l]),y+27,fill='#bf4048',width=2,dash=(4,3))
        label(39,655,'红线为行程上限    ·    青色轻块    /    橙色重块    ·    数值为实际位置（mm）',11)
        label(40,701,f'执行时间   {k+1} ms',12)
    else:label(40,508,'正在准备真实 MuJoCo 轨迹。可用右上角菜单切换限位和外力。',12)
    label(33,753,Path('live/note').read_text().strip(),11,'#006e6c')
    R.after(60,draw)
draw();R.mainloop()
