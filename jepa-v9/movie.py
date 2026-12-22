from display import *
from audit import names,read,offset
import subprocess
rows=read()
proc=subprocess.Popen('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=672 framerate=22/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=3000000 ! webmmux ! filesink location=V9-chopsticks.webm'.split(),stdin=subprocess.PIPE)
t=Display(2);t.sink=proc.stdin
try:
    for k in dict.fromkeys(max(range(15),key=lambda j:quality(rows[j*4+h])) for h in [0,1,2]):
        for h in range(3):
            r=rows[4*k+h];x=t.play(0,scene(92600,k),names[h],r['v'])
            assert x['reason']==r['reason'] and x['both_carry']==r['both_carry']
finally:
    proc.stdin.close();proc.wait();t.close()
assert proc.returncode==0
