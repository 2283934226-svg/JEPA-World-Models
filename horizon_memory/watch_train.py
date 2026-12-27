from motion import *
from monitor import reuse,WIN
reuse()
cv2.namedWindow(WIN,cv2.WINDOW_NORMAL);cv2.resizeWindow(WIN,1100,740);cv2.moveWindow(WIN,90,70)
while not Path("samples.jsonl").exists() or Path("samples.jsonl").stat().st_size<2000:time.sleep(.5)
while True:
    for (i,g,k,j),reason,n in list(map(json.loads,open('samples.jsonl'))):
        if i not in focus or n<8:continue
        c=scenes(i,g,9)[k];e=setup(i);e.window=None;e.prepare(c);e.window=e
        e.view.azimuth=expand.menu(i)[j,10]+125;e.caption='TRAIN | random wrist and fingers'
        r=run(e,c,j,[[0.,0.],[0.,0.]],rng=np.random.default_rng(g+31*j+k),title='TRAIN')
        print(i,j,r['reason'],flush=True)
