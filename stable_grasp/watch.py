from tune import *
from monitor import reuse,WIN
reuse();cv2.namedWindow(WIN,cv2.WINDOW_NORMAL);cv2.resizeWindow(WIN,1100,740)
k=0
while True:
    rows=[json.loads(l) for l in open('calibration.jsonl') if l.endswith('\n')]
    sub=[r for r in rows if r['i']==IDS[k%4]] or rows
    x=sorted(sub,key=score,reverse=True)[k//4%min(10,len(sub))]
    i=x['i'];e=lab.setup(i);c=scenes(i,x['g'],9)[x['k']]
    e.window=None;e.prepare(c);e.window=e;e.caption=f"Calibration replay {no.ALL_NAMES[i]} P{x['p']}";e.view.azimuth=x['a'][10]+125
    r=run(e,c,x['j'],zero,title=e.caption,pose=x['a'])
    print(e.caption,r['reason']);k+=1
