import closed as C
from closed import *
from monitor import Player,WIN
def write(d,img):
    _,g,mu=d.conditions
    frame=np.full((646,960,3),[15,27,43],np.uint8);frame[:576]=img;frame[:48]=[15,27,43]
    label=f'LIVE  |  {d.mode}  |  seed {d.seed}  |  {no.ALL_NAMES[d.obj]}  {g}g  mu {mu:.2f}  |  P{d.j}   plans {len(d.times)}'
    for y,s in [(31,label),(603,Path('status').read_text().strip()[:85]),(630,'Cyan: thumb   Yellow: fingers   Red: overlap limit   |   Q: close')]:
        cv2.putText(frame,s,(14,y),0,.59,(97,242,205),1,cv2.LINE_AA)
    cv2.imshow(WIN,frame[:,:,::-1])
    if cv2.waitKey(10) in (27,113) or cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
if __name__=='__main__':
    init_eval(False)
    C.images=np.load(SPLIT+'.npy')
    cv2.namedWindow(WIN,cv2.WINDOW_NORMAL);cv2.resizeWindow(WIN,1100,740);cv2.moveWindow(WIN,90,70)
    k=0
    while True:
        ix=[0,12,23,19,4,13,17,10][k%8]+8*((k//8)%6)
        seed=SEEDS[k%3]
        for mode in (['normal',['remap','blank','shuffle'][k%3]] if SPLIT=='old' else ['normal']):
            d=Player(TEST[ix%8]);d.seed=seed;d.mode=mode;d.write=lambda img:write(d,img)
            try:
                r=control(ix,seed,mode,d)
                print(ix,seed,mode,r['j'],r['reason'],flush=True)
            finally:d.render.close();d.camera.close()
        k+=1
