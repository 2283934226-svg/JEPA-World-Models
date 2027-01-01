import tkinter as tk,json
from pathlib import Path
from tkinter import ttk
D=json.loads(Path('replay.html').read_text().split('const D=')[1].split(',el=id=>')[0])
root=tk.Tk();root.title('4F-5   |   MuJoCo  ·  逐模型选力与三种子结果')
root.geometry('1090x805+220+36')
tabs=ttk.Notebook(root);tabs.pack(expand=True,fill='both')
c=tk.Canvas(tabs,bg='#f4f8fc',highlightthickness=0)
tabs.add(c,text='  01    回放选力  ')
p=tk.PhotoImage(file='preview.png');panel=ttk.Label(tabs,image=p,anchor='center');tabs.add(panel,text='  02    结果图表  ')
def text(x,y,s,size=12,col='#16364e',bold=False):
    c.create_text(x,y,text=s,font=('Noto Sans CJK SC',size,'bold' if bold else 'normal'),anchor='w',fill=col,tags='line')
def box(x,y,w,h,color):c.create_rectangle(x,y,x+w,y+h,fill=color,outline='',tags='line')
def combo(x,items,idx,w):
    b=ttk.Combobox(c,values=items,width=w,state='readonly');b.place(x=x,y=93);b.current(idx);b.bind('<<ComboboxSelected>>',lambda ev:select(-1));return b
w=combo(33,['世界 A','世界 B'],0,9)
l=combo(181,['128 mm','152 mm','180 mm'],2,10)
s=combo(343,['种子 '+str(i) for i in (2701,2702,2703)],0,12)
b=combo(530,['测量 '+str(i+1) for i in range(8)],0,9)
f=combo(688,[f'{v:.3f} N' for v in D['f']],8,12)
t=tk.Scale(c,from_=1,to=160,orient='horizontal',showvalue=False,highlightthickness=0,bg='#f4f8fc',command=lambda v:None)
t.place(x=185,y=348,width=645)
playing=True
def toggle():
    global playing
    playing=not playing;btn.config(text='暂停' if playing else '继续')
btn=ttk.Button(c,text='暂停',command=toggle);btn.place(x=891,y=346)
def pick(i):
    L=l.current()+1;W=w.current();g=D['score'][L][W]
    return g.index(max(g)) if i==5 else D['choice'][i][s.current()][L-1][W][b.current()]
def select(i):
    global playing
    if i>=0:f.current(pick(i))
    t.set(1);playing=True;btn.config(text='暂停')
for i,m in enumerate(D['models']+['物理最优']):
    ttk.Button(c,text=m,command=lambda i=i:select(i),width=13).place(x=35,y=437+42*i)
def draw():
    c.delete('line');box(0,0,1100,76,'#13344c')
    text(32,24,'4F-5    /    第 34 组    ·    首个触及 180 mm 上限的样本    ·    MuJoCo 仿真回放',14,'white',1)
    text(32,54,'选择条件，点击下方模型名回放它选的力。红线为限位，青色为轻块，橙色为重块，位置单位 mm。',11,'#acf0e4')
    if playing:t.set(t.get()%160+1)
    k=t.get()-1;W=w.current();L=l.current()+1;F=f.current()
    X=lambda v:130+(v-80)*7.2
    for a in range(80,191,10):text(X(a)-10,150,str(a),9)
    for j,u in enumerate([0,L]):
        y=201+j*87;text(25,y,str(D['limits'][u])+' mm',12,bold=True)
        for z,col in enumerate(['#008378','#cd6026']):
            pos=D['pos'][u][W*2+z][F][k];yy=y-14+z*28
            box(130,yy-1,800,2,'#d5e0ea');box(X(pos)-6,yy-6,12,12,col);text(952,yy,f'{pos:.3f}',11,col)
        x=X(D['limits'][u]);c.create_line(x,y-31,x,y+31,width=2,fill='#be4545',dash=(3,3),tags='line')
    text(34,360,f'{k+1} / 160 ms')
    g=D['score'][L][W];top=max(g)
    for x,v in zip([40,240,400,560,781],['点击回放','所选力 N','是否触限','实际间距 mm','损失 mm']):text(x,407,v,12,bold=True)
    for i in range(6):
        a=pick(i);y=452+i*42;box(24,y-18,1032,36,'#d6f2ec' if F==a else 'white')
        for x,v in zip([240,400,560,781],[f"{D['f'][a]:.3f}",'是' if D['active'][L][W][a] else '否',f'{g[a]:.4f}',f'{top-g[a]:.4f}']):text(x,y,v)
    text(35,714,'主匹配损失（mm）   MLP 0.866   /   MLP-JEPA 0.902   /   GRU 0.881   /   GRU-JEPA 0.913   /   10NN 1.080',11,'#006e6c',1)
    text(35,745,'本例展示单次决策。总体比较见「结果图表」，含 3,200 组、三个种子和每世界八次测量。',11)
    root.after(48,draw)
select(3);draw();root.mainloop()
