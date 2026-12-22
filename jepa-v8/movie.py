from display import *
import subprocess
proc=subprocess.Popen('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=672 framerate=22/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=3000000 ! webmmux ! filesink location=V8-contact.webm'.split(),stdin=subprocess.PIPE)
rows=list(map(json.loads,open('test.jsonl')))
try:
    for d in [68,72,62,1,2]:
        g=[x for x in rows if x['diameter']==d]
        k=max(range(len(g)//2),key=lambda i:(g[2*i+1]['passed'],not g[2*i]['passed'],g[2*i+1]['opposed_ms'],g[2*i+1]['mass']))
        task=Display(d);task.sink=proc.stdin
        try:
            for idx in ([0,1] if d in [68,72] else [1]):
                r=g[k*2+idx];case=scenes(d,83001+d,len(g)//2)[k]
                task.gains=r['gains'];task.shift=np.array(r['shift'])
                task.caption=('FEEDBACK' if idx else 'BASELINE')+f' #{k+1}'
                task.view.azimuth=(library()[r['plan'],10] if d>2 else 270)+125
                x=task.run7(case,r['plan'],task.caption)
                print(d,k+1,idx,x['reason'],r['reason']);assert x['reason']==r['reason']
        finally:task.close()
finally:
    proc.stdin.close();proc.wait()
assert proc.returncode==0
