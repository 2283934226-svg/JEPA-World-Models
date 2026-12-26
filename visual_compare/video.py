import live as L
from lab import *
import subprocess
L.warm(False);L.closed=True;L.recording=True
L.pipe=subprocess.Popen('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=646 framerate=22/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=3000000 ! webmmux ! filesink location=rendering.webm'.split(),stdin=subprocess.PIPE)
try:
    for a in map(json.loads,open('highlights.jsonl')):
        r=L.live(a['obj'],a['case'],a['method'])
        assert r['reason']==a['reason'] and r['max_overlap_mm']==a['max_overlap_mm']
finally:L.pipe.stdin.close();L.pipe.wait()
assert L.pipe.returncode==0
Path("rendering.webm").replace("matched.webm")
