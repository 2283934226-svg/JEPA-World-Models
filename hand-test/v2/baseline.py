import sys; sys.path.insert(0,"..")
from simulate import *
import cv2,time
t=Film()
t.view.lookat[:]=[0,.035,.08]
t.view.distance,t.view.elevation,t.view.azimuth=.54,-30,375
name='OmniHand 3 | Fast-JEPA experiment | MuJoCo'
cv2.namedWindow(name,cv2.WINDOW_NORMAL)
cv2.resizeWindow(name,960,576)
def write(img):
    img[:48]=[18,25,33]
    cv2.putText(img,caption,(14,31),cv2.FONT_HERSHEY_SIMPLEX,.64,(123,255,208),1,cv2.LINE_AA)
    cv2.imshow(name,img[:,:,::-1])
    if cv2.waitKey(47) in (27,113) or cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1: raise SystemExit
t.write=write
try:
    k=0
    while k<8 and not Path("v2/queue.json").exists():
        i,j=k,0
        caption=f'Baseline | pen | case {i}  release {j} | {sum(1 for _ in open("trials.jsonl"))}/408 simulated | Q: close'
        run((i,j),t)
        k+=1
    if False:
        for _ in range(2):
            for i,j in json.load(open('examples.json')):
                caption=f'Fast-JEPA selected | held-out case {i}  release {j} | Q: close'
                run((i,j),t)
finally:
    t.render.close();t.camera.close();cv2.destroyAllWindows()
