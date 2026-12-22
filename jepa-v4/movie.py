from simulate import *
from watch import Small,cv2
import os
os.chdir(Path(__file__).resolve().parent)
import subprocess
def movie():
    assert Path("picked.json").exists()
    groups=json.loads(Path('picked.json').read_text())
    base,new=groups['fixed'],groups['v4']
    chosen=[]
    for a,b in [(False,True),(True,False),(True,True),(False,False)]:
        ids=[j for j in range(120) if base[j]['passed']==a and new[j]['passed']==b]
        ids.sort(key=lambda j:base[j]['plan']==new[j]['plan'])
        if ids:chosen.append(ids[0])
    t=Small()
    cmd='gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=1440 height=432 framerate=21/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=3000000 ! webmmux ! filesink location=v4.webm'
    proc=subprocess.Popen(cmd.split(),stdin=subprocess.PIPE)
    try:
        for i in chosen:
            c=scenes('fresh')[i]
            pure.options=L[category(c[0])]
            clips=[]
            for name,ref in [('Fixed',base[i]),('Fast-JEPA v4',new[i])]:
                frames=[]
                def write(img):
                    img[:48]=[18,25,33]
                    cv2.putText(img,f"{name} | #{i+1} {ref['shape']} | plan {ref['plan']}",(16,32),cv2.FONT_HERSHEY_SIMPLEX,.77,(115,248,211),2,cv2.LINE_AA)
                    frames.append(cv2.resize(img,(720,432),interpolation=cv2.INTER_AREA))
                t.write=write
                r=pure.run((c,ref['plan'],i),t,name)
                print(i+1,name,r['reason'],ref['reason'])
                assert r['reason']==ref['reason']
                clips.append(frames)
            for n in range(max(map(len,clips))):
                frame=np.hstack([x[min(n,len(x)-1)] for x in clips])
                proc.stdin.write(frame.tobytes())
                cv2.imshow("OmniHand 3 | Fixed vs Fast-JEPA v4",frame[:,:,::-1]); cv2.waitKey(45)
    finally:
        proc.stdin.close();proc.wait();t.render.close();t.camera.close()
if __name__=='__main__':movie()
