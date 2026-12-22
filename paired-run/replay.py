import sys,json,cv2
sys.path.insert(0,'/home/user/mujoco/OmniHand')
from watch_optimized import Movie,OUT,scenarios,LEVELS,np,export
from pathlib import Path
jobs=scenarios(17334,LEVELS,10)+scenarios(17934,[[169],[12,16,22],[]],10)
def play(t,live):
    t.view.lookat[:]=[0,.035,.08]
    t.view.distance,t.view.elevation=.56,-30
    t.timing=json.loads((OUT/'timing.json').read_text())
    ref=json.loads((OUT/'selected.json').read_text())
    par=np.load(OUT/'offsets.npy')
    order=[27,70,102,139,151,77,6,110,87,56,116,173]
    for i in order:
        if live and Path('switch').exists():return
        c,g=jobs[i]
        t.label=f'Baseline #{i+1}'
        t.view.azimuth=ref[i]['params'][10]+[145,105,145][c[0]]
        r=t.trial_run((c,g,par),'Baseline')
        print(i+1,r['reason'],flush=True)
if __name__=='__main__':
    t=Movie()
    def write(img):
        cv2.imshow('OmniHand 3 | 180 matched scenes | baseline replay | Q closes',img[:,:,::-1])
        if cv2.waitKey(39) in (27,113):raise SystemExit
    t.write=write
    try:play(t,True)
    finally:t.render.close();t.camera.close();cv2.destroyAllWindows()
