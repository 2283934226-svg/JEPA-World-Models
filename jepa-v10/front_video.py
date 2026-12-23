from display import *
import subprocess, json
proc=subprocess.Popen('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=672 framerate=22/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=3000000 ! webmmux ! filesink location=V10-front.webm'.split(),stdin=subprocess.PIPE)
t=Display(2);t.sink=proc.stdin
v=json.load(open('policy.json'))['front']
try:
    # scenes 2 and 3 = strict passes; 7 and 8 = held but placement near-miss; 1 = penetration failure
    for k in [1,2,6,7,0]:
        t.play(k,scene(93600,k),'front',v)
finally:
    proc.stdin.close();proc.wait();t.close()
