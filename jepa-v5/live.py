from simulate import *
from watch import Small,cv2
import os
os.chdir(Path(__file__).resolve().parent)
win='OmniHand 3 | MuJoCo - JEPA V5 | Q closes viewer only'
cv2.namedWindow(win,cv2.WINDOW_NORMAL)
cv2.resizeWindow(win,1440,960)
task=Small()
def tail(f):
    return Path(f).read_text().strip().splitlines()[-1] if Path(f).exists() and Path(f).stat().st_size else ''
def write(im):
    frame=np.zeros((640,960,3),np.uint8)
    frame[:576]=im;frame[576:]=[9,16,26]
    status=tail('simulation.log') if not Path('results.txt').exists() else 'Simulation finished'
    cv2.putText(frame,'V5   |   MuJoCo: '+status+'   |   '+tail('train.log')[:62],(15,601),0,.54,(90,232,202),1,cv2.LINE_AA)
    cv2.putText(frame,tail('results.txt') or 'Sample replay  /  cyan: thumb  /  yellow: hand  /  Q: close viewer only',(15,627),0,.52,(218,223,255),1,cv2.LINE_AA)
    cv2.imshow(win,frame[:,:,::-1])
    if cv2.waitKey(27) in (113,27) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:raise SystemExit
task.write=write
try:
    k=0
    while True:
        ids=[6,0,1,6,2,3,7,4,5]
        i=ids[k%9]
        if Path('testplans.json').exists():
            name='fresh';idx=(k//9%15)*8+i;plan=json.load(open('testplans.json'))[idx];label='V5 TEST'
        elif Path('valplans.json').exists():
            name='valid';idx=(k//9%6)*8+i;ep,plans=json.load(open('valplans.json'));plan=plans[idx];label=f'V5 VALID  ep {ep}'
        else:
            name='train';idx=(k//9%24)*8+i;plan=(k+3)%6;label='V5 DATA'
        case=scenes(name)[idx];pure.options=L[category(i)]
        res=pure.run((case,plan,idx),task,f'{label}  /  {idx+1}  /  plan {plan}')
        print(label,idx+1,plan,res['reason'])
        k+=1
finally:
    task.camera.close();task.render.close();cv2.destroyAllWindows()
