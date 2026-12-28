from rollout import *
from monitor import reuse,WIN
reuse();cv2.namedWindow(WIN,cv2.WINDOW_NORMAL);cv2.resizeWindow(WIN,1100,740);cv2.moveWindow(WIN,65,55)
n=0
while True:
    if group=='train':
        i,k,j=33+(n*5)%8,[0,2,4,6,8][n%5],J[(n*5+3+n//8)%12]
        title=f'SAMPLE P{j}'
    else:
        rows=json.load(open('early_replay.json'));v=rows[n%len(rows)]
        i,k,j=v['i'],v['k'],v['j'];title=f"{v['method']} P{j} early {v['pr']:.0%} | {v['seed']}"
    r=play((i,k,j),title)
    print(title,r['shape'],r['reason'])
    if group!='train' and 'reason' in v:assert r['reason']==v['reason'] and r['peak']==v['peak']
    n+=1
