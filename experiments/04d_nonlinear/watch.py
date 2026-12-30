from pathlib import Path
import cv2 as c, numpy as np, json,time,sys,subprocess
root=Path(__file__).resolve().parent
win='JEPA | Experiment 4D - MuJoCo | Q close'
record='record' in sys.argv
if record:
 pipe=subprocess.Popen('gst-launch-1.0 -q fdsrc ! rawvideoparse format=bgr width=1080 height=650 framerate=30/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=2000000 ! webmmux ! filesink location=experiment4d.webm'.split(),stdin=subprocess.PIPE)
else:
 c.namedWindow(win,c.WINDOW_NORMAL);c.resizeWindow(win,1080,650);c.moveWindow(win,40,50)
white=(244,240,225);mint=(185,224,68);gold=(60,174,255);muted=(176,154,131)
def label(s,x,y,col=white,sz=.63):
 c.putText(im,str(s),(x,y),0,sz,col,1,c.LINE_AA)
def line(x,y,u,v,col=muted,w=1):c.line(im,(x,y),(u,v),col,w,c.LINE_AA)
start=None;frame=0
ref=None
while True:
 im=np.full((650,1080,3),(36,27,17),np.uint8)
 label('04D   /   NONLINEAR SLIDERS',32,44,mint,.95)
 label('MuJoCo    /    twin sliders',740,43)
 status=json.loads((root/'progress.json').read_text()) if (root/'progress.json').exists() else {}
 rows=status.get('rows',[])
 label(status.get('msg','Preparing 4D    |    600 training pairs    +    120 evaluation pairs'),32,89)
 line(32,112,1045,112)
 label('MODEL           SEED   MAE    BEST',30,156,muted,.58)
 done=len(rows)==12
 if done and start is None:start=time.monotonic()
 elapsed=(frame/30 if record else time.monotonic()-start) if done else 0
 idx=int(elapsed/5)%12 if done else len(rows)-1
 for i,r in enumerate(rows):
    y=190+33*i
    if i==idx:c.rectangle(im,(21,y-25),(397,y+9),(82,65,34),-1)
    for s,x in [(r['model'],32),(r['seed'],165),(f"{r['mae']:.2f}",239),(f"{r['hits']}",321)]:label(s,x,y,mint if i==idx else white,.53)
 line(412,134,412,566)
 if rows:
    r=rows[idx];k=min(320,int((elapsed%5)*80)) if done else 320
    label(f"{r['model']}  /  {r['seed']}     REPLAY    {k} ms",444,155)
    label("A  1.2 kg    B  2.0 kg",444,202,mint);label(f"Best  {r['best']:.2f} N",820,202,gold)
    if ref is None:ref=np.load(root/'data.npz')['demo'][8]
    label('mm   /   stop 118    |    grey = 5 N, final gap %.2f mm'%abs(ref[0,-1]-ref[1,-1]),445,252,muted,.56)
    for path in ref:
        pts=np.array([[474+j*550//320,480-round(v*1.5)] for j,v in enumerate(path[:k+1])],np.int32)
        c.polylines(im,[pts],False,(155,155,155),2,c.LINE_AA)
    for y in [300,390,480]:line(474,y,1024,y,(73,63,48))
    for x in range(474,1024,16):line(x,303,x+8,303,gold)
    line(749,277,749,495)
    for sign,y in [(120,304),(60,394),(0,484)]:label(sign,430,y,muted,.48)
    for key,col in [('b',gold),('a',mint)]:
        pts=np.array([[474+j*550//320,480-round(v*1.5)] for j,v in enumerate(r[key][:k+1])],np.int32)
        c.polylines(im,[pts],False,col,3,c.LINE_AA);c.circle(im,tuple(pts[-1]),6,col,-1)
    label('0',470,518);label('160 ms',712,518);label('320 ms',952,518)
    label(f"Force {2.943 if k<=160 else r['force']:.3f} N     |     Gap {abs(r['a'][k]-r['b'][k]):.3f} mm",450,563,mint,.73)
 else:
    label('HISTORY   /   2.943 N for 160 ms',451,192)
    label('Spring + damping + dry friction',451,253,mint)
    label('Soft stop at 118 mm',451,303,gold)
    label('Identical motion before intervention',451,364)
    label('Candidates: 1 to 5 N + unchanged force',451,418,muted)
    label('Seeds     2701     2702     2703',451,466,muted)
 label('1-NN baseline   87 / 120',34,580,gold,.5)
 line(32,590,1045,590);label('MAE = signed gap error (mm)    /    BEST = optimal force picks out of 120',32,626,muted,.56)
 if record:
    pipe.stdin.write(im.tobytes());frame+=1
    if frame>=1800:pipe.stdin.close();pipe.wait();break
 else:
    label('Q  close',957,626)
    c.imshow(win,im)
    if c.waitKey(30) in [27,113] or c.getWindowProperty(win,c.WND_PROP_VISIBLE)<1:break
