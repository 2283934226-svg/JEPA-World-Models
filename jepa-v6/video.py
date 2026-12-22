from display import *
import subprocess
r=list(map(json.loads,open('test.jsonl')))
epoch,plans=json.load(open('testplans.json'))
d=Display()
cmd='gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=640 framerate=22/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=2900000 ! webmmux ! filesink location=V6-wrist.webm'
proc=subprocess.Popen(cmd.split(),stdin=subprocess.PIPE)
d.sink=proc.stdin
try:
    for i,j,label in [(0,1,'SIDE'),(0,2,'SIDE TURN'),(0,3,'REVERSE'),(0,4,'TILT TURN'),(47,2,'SIDE TURN'),(47,plans[47],'V6 PICK'),(18,plans[18],'V6 PICK')]:
        x=d.show('test',i,j,label)
        assert x['reason']==r[i*6+j]['reason']
finally:
    proc.stdin.close();proc.wait();d.camera.close();d.render.close()
assert proc.returncode==0
