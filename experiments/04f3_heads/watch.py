import tkinter as tk, json,time
from pathlib import Path
from tkinter import ttk
R=tk.Tk();R.title('4F-3  |  JEPA  ·  物理表征与反事实选力');R.geometry('1080x735+80+60')
c=tk.Canvas(R,bg='#f4f8fc',highlightthickness=0);c.pack(fill='both',expand=True)
def label(x,y,s,size=13,fg='#183550',bold=False):
    c.create_text(x,y,text=s,font=('Noto Sans CJK SC',size,'bold' if bold else 'normal'),fill=fg,anchor='w')
def rec(a,b,d,e,col):c.create_rectangle(a,b,d,e,fill=col,outline='')
def read(name):
    p=Path(name+'.json')
    return json.loads(p.read_text()) if p.exists() else {}
s=tk.Scale(R,from_=0,to=159,orient=tk.HORIZONTAL,showvalue=False,highlightthickness=0,bg='#f4f8fc')
s.place(x=260,y=630,width=580)
playing=True
def toggle():
    global playing
    playing=not playing;btn.config(text='暂停回放' if playing else '继续回放')
btn=ttk.Button(R,text='暂停回放',command=toggle);btn.place(x=890,y=625,width=110)
def draw():
    c.delete('all')
    rec(0,0,1300,97,'#112e49')
    label(33,29,'4F-3    /    JEPA     •     WORLD MODELS                                     MuJoCo    /    仅训练与开发数据',13,'#7ed9da',1)
    phase=Path('phase.txt').read_text().strip()
    label(33,66,phase,17,'white',1)
    label(35,126,'01   冻结融合表征    /    只训练评分头',15,bold=1)
    label(44,165,'模型与种子',11)
    for x,k in zip([290,510,730],['2701','2702','2703']): label(x,165,k,12,bold=1)
    for i,m in enumerate(['MLP','MLP-JEPA','GRU','GRU-JEPA']):
        y=198+36*i;label(44,y,m,12)
        for j,seed in enumerate([2701,2702,2703]):
            x=222+j*224;a=read(m+'_'+str(seed));v=a.get('epoch',0)
            rec(x,y-6,x+142,y+6,'#deeaef')
            if v:rec(x,y-6,x+142*v/36,y+6,'#00837e')
            label(x+150,y,f'{v}/36',10)
    label(40,337,'每格同步拟合终点、绝对间距、候选间距差三种头。保留原头与 10NN。',12)
    label(35,380,'02   机械限位    /    配对仿真',15,bold=1)
    L=read('limit');g=L.get('groups',0)
    rec(390,372,860,385,'#deeaef')
    if g:rec(390,372,390+470*g/200,385,'#00837e')
    label(887,378,f'{g} / 200 组',12)
    if 'pos' in L:
        if playing:s.set((s.get()+1)%160)
        k=s.get()
        label(36,415,'开发组 0   /   世界 B   /   5 N     ·     真实仿真轨迹慢放     ·     青色为轻块，橙色为重块',11)
        for i,lim in enumerate([118,300]):
            y=485+93*i;label(36,y,f'{lim} mm',13,bold=1)
            def X(a):return 175+(a-65)*8
            for a in range(70,161,10):
                label(X(a)-10,y-33,str(a),9)
            for j,color in enumerate(['#00837e','#dd7337']):
                yy=y-10+20*j
                rec(175,yy-1,946,yy+1,'#ccd8e5')
                p=L['pos'][i][j][k];x=X(p)
                rec(x-6,yy-6,x+6,yy+6,color)
                label(957,yy,f'{p:.2f}',10,color)
            if i==0:c.create_line(X(lim),y-26,X(lim),y+25,fill='#b13d34',width=2,dash=(4,3))
        label(42,640,f'执行时间   {k+1} ms',12)
    else:label(40,488,'等待仿真分支复算。轨迹将按实际记录回放。',13)
    label(32,698,Path('note.txt').read_text().strip(),11,'#006e6c')
    R.after(55,draw)
draw();R.mainloop()
