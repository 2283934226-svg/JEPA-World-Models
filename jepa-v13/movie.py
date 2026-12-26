from watch import *
import subprocess
rows=list(map(json.loads,open('test.jsonl')))
paired=list(csv.DictReader(open('paired.csv')))
def result(method,i,k):
    x=next(x for x in paired if x['method']==method and x['object']==no.ALL_NAMES[i] and int(x['case'])==k)
    return rows[((i-39)*18+k)*8+int(x['plan'])]
proc=subprocess.Popen('gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=646 framerate=22/1 ! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=3000000 ! webmmux ! filesink location=V13-contacts.webm'.split(),stdin=subprocess.PIPE)
class Record(Player):
    def write(self,img):
        _,g,mu=self.conditions
        frame=np.full((646,960,3),[15,27,43],np.uint8);frame[:576]=img;frame[:48]=[15,27,43]
        for y,s in [(31,f'{self.caption} | {no.ALL_NAMES[self.obj]}  {g}g   mu {mu:.2f}'),(603,'MuJoCo   /   JEPA   /   paired test replay'),(630,'Cyan: thumb    Yellow: other fingers    Red: penetration limit')]:
            cv2.putText(frame,s,(14,y),0,.6,(97,242,205),1,cv2.LINE_AA)
        proc.stdin.write(frame.tobytes())
try:
    for i in (39,40):
        d=Record(i)
        try:
            for ok in [True,False]:
                choices=[k for k in range(18) if result('V13',i,k)['passed']==ok]
                if not choices:continue
                k=max(choices,key=lambda k:(result('V12',i,k)['passed']!=ok,result('V13',i,k)['mass']))
                for label in ['V12','V13']:
                    x=result(label,i,k);a=np.array(x['params'])
                    d.v[10:14]=a[21:];d.view.azimuth=a[10]+125
                    d.caption=f'{label} #{k+1} tilt {a[11]:.0f} yaw {a[10]:.0f}'
                    r=run_action(d,scenes(i,136000,18)[k],a[:21],d.caption)
                    print(i,d.caption,r['reason']);assert r['reason']==x['reason']
        finally:d.render.close();d.camera.close()
finally:proc.stdin.close();proc.wait()
assert proc.returncode==0
