from display import *
import subprocess
epoch,plans=json.load(open('testplans.json'))
rows=[json.loads(l) for suf in ['','-extra'] for l in open('test'+suf+'.jsonl')]
r={x['index']:x for x in rows if x['plan']==plans[x['index']]}
proc=subprocess.Popen('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=672 framerate=22/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=3000000 ! webmmux ! filesink location=V7-contacts.webm'.split(),stdin=subprocess.PIPE)
try:
    for diameter in (62,68,56,50):
        d=Display(diameter);d.sink=proc.stdin
        try:
            for ok in (True,False):
                ids=[i for i in sorted(r) if r[i]['diameter']==diameter and r[i]['passed']==ok]
                if not ids:continue
                i=max(ids,key=lambda k:(abs(r[k]['params'][18]),r[k]['mass']))
                x=d.show('test',i,plans[i],'V7 TEST')
                assert x['reason']==r[i]['reason']
        finally:d.close()
finally:
    proc.stdin.close();proc.wait()
assert proc.returncode==0
