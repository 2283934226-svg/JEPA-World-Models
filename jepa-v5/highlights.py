from simulate import *
from watch import Small,cv2
import os,subprocess
os.chdir(Path(__file__).resolve().parent)
groups=json.loads(Path('selected.json').read_text())
rows=groups['V5']
cases=scenes('fresh')
ids=[]
for shape in [6,7,0,1,2,3,4,5]:
    for passed in ([True,False] if shape==6 else [None]):
        choices=[i for i,r in enumerate(rows) if i%8==shape and (passed==None or r['passed']==passed)]
        if choices:ids.append(choices[0])
task=Small()
cmd='gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=576 framerate=21/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=2600000 ! webmmux ! filesink location=preview.webm'
proc=subprocess.Popen(cmd.split(),stdin=subprocess.PIPE)
def write(img):
    proc.stdin.write(img.tobytes())
task.write=write
try:
    for i in ids:
        r=rows[i];case=cases[i];pure.options=L[category(case[0])]
        x=pure.run((case,r['plan'],i),task,f"V5 TEST REPLAY  /  {i+1}  /  plan {r['plan']}")
        print(i+1,r['shape'],x['reason'],r['reason'])
        assert r['reason']==x['reason']
finally:
    proc.stdin.close();proc.wait();task.camera.close();task.render.close()
assert proc.returncode==0
Path('preview.webm').replace('OmniHand3-V5.webm')
