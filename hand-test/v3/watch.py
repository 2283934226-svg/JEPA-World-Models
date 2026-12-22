from task import *
import cv2
t=Film()
t.view.lookat[:]=[0,.035,.08]
t.view.distance,t.view.elevation,t.view.azimuth=.54,-30,375
name='OmniHand 3 | Fast-JEPA v3 | Q to close'
cv2.namedWindow(name,cv2.WINDOW_NORMAL)
cv2.resizeWindow(name,960,576)
def write(img):
    img[:48]=[18,25,33]
    cv2.putText(img,caption,(14,31),cv2.FONT_HERSHEY_SIMPLEX,.63,(123,255,208),1,cv2.LINE_AA)
    cv2.imshow(name,img[:,:,::-1])
    if cv2.waitKey(40) in (27,113) or cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1: raise SystemExit
t.write=write
try:
    for k in range(160):
        files=[p for p in ['probe','search','train','valid','chosen'] if Path(p+'.jsonl').exists() and Path(p+'.jsonl').stat().st_size>2000]
        if not files: time.sleep(1);continue
        label=files[-1]
        lines=Path(label+'.jsonl').read_text().splitlines()
        rows=[json.loads(l) for l in lines if l.endswith('}')]
        group=[x for x in rows if x['passed']==(k%3!=2)] or rows
        r=group[(k*7)%len(group)]
        caption=('Fast-JEPA selected' if label=='chosen' else 'Candidate replay: '+label)+f" | case {r['id']} | {r['mass_g']} g | {len(rows)} runs | open {r['a'][9]} ms"
        run((r['id'],(1,np.array(r['spawn']),np.array(r['target'])),r['mass_g'],r['a']),t)
        if label=="chosen" and k%10==9:break
finally:
    t.render.close();t.camera.close();cv2.destroyAllWindows()
