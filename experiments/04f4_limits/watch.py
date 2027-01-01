import tkinter as tk, json,time
from pathlib import Path
from tkinter import ttk
R=tk.Tk();R.title('4F-4  |  JEPA  ·  物理表征与反事实选力');R.geometry('1110x790+80+60')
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
limits=[118,142,166,128,152,180]
combo=ttk.Combobox(R,state='readonly',values=[f'{v} mm' for v in limits],width=11)
combo.current(0);combo.place(x=720,y=395)
force=ttk.Combobox(R,state='readonly',values=[f'{1+j*.5:g} N' for j in range(9)],width=10)
force.current(8);force.place(x=910,y=395)
sample=None
def draw():
    global sample
    c.delete('all')
    rec(0,0,1600,97,'#112e49')
    label(33,29,'4F-4    /    JEPA     •     WORLD MODELS                                 MuJoCo    /    物理边界与动作效应',13,'#7ed9da',1)
    label(33,67,Path('live/phase').read_text().strip(),16,'white',1)
    label(35,125,'物理复算',14,bold=1)
    n=read('sim').get('n',0)
    rec(171,120,825,132,'#d9e6f0')
    if n:rec(171,120,171+654*n/800,132,'#0e8076')
    label(850,124,f'{n} / 800 组',12)
    label(35,168,'模型训练',14,bold=1)
    for j in range(3):label(293+274*j,168,str(2701+j),12,bold=1)
    for i,m in enumerate(['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN']):
        y=201+35*i;label(38,y,m,12)
        for j in range(3):
            x=200+j*274
            for u,k in enumerate(['true','hidden']):
                n=read(f'{m}_{2701+j}_{k}').get('n',0)
                rec(x,y-9+11*u,x+168,y-1+11*u,'#deeaef')
                if n:rec(x,y-9+11*u,x+168*n/36,y-1+11*u,['#008378','#ce7732'][u])
                label(x+176,y-6+12*u,str(n)+'/36',8)
    label(38,370,'青色为真实限位，橙色为隐藏限位。打乱时复用真实限位模型。10NN 显示训练库进度。',11)
    label(36,411,'开发组 0   /   世界 B    ·    配对轨迹慢放',14,bold=1)
    if sample is None and Path('live/sample.json').exists():sample=read('sample')
    if sample is not None:
        if playing:s.set((s.get()+1)%160)
        k=s.get();idx=combo.current()
        for i,l in enumerate([idx,3 if idx!=3 else 0]):
            y=490+i*109;label(36,y,f'{limits[l]} mm',13,bold=1)
            def X(a):return 160+(a-50)*5.9
            for a in range(60,181,20):label(X(a)-9,y-34,str(a),9)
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
