"""Export samples from dual_rgb training. Uses GStreamer VP8."""
from contextlib import nullcontext
from dual_rgb import Dual, OUT, np, mj, cv2, replay_samples
from grasp_checked import paint_contacts


class Recorder(Dual):
    def __init__(self):
        super().__init__()
        self.window = self
        self.render = mj.Renderer(self.trial.model,height=480,width=640)
        self.view = mj.MjvCamera()
        self.view.lookat[:] = [-.005,.056,.115]
        self.view.distance,self.view.azimuth,self.view.elevation = .52,155,-22
        self.frames = 0

    def is_running(self):
        return True

    def lock(self):
        return nullcontext()

    def set_images(self, pair):
        self.panel = pair[1]

    def draw(self,phase,snap,worst):
        self.last = snap,worst
        self.frames += 1
        if self.frames%2 and not phase.startswith(("PASS","FAIL")):
            return True
        self.render.update_scene(self.trial.data,camera=self.view,scene_option=self.camera.options)
        self.user_scn = self.render.scene
        # Append overlays without clearing the physical scene.
        base = self.user_scn.ngeom
        class Overlay:
            def __init__(self,scene):
                self.geoms = scene.geoms[base:]
                self.ngeom = 0
        scene = self.user_scn
        self.user_scn = Overlay(scene)
        paint_contacts(self,snap,worst)
        scene.ngeom = base+self.user_scn.ngeom
        if hasattr(self, "payload_overlay"):
            self.payload_overlay(scene)
        self.inset(snap,worst)
        img = np.full((576,960,3),[18,25,33],dtype=np.uint8)
        img[48:528,:640] = self.render.render()
        img[88:496,640:] = self.panel
        def label(x,y,text,color=(230,240,248),scale=.54):
            cv2.putText(img,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
        label(18,30,self.title.replace("TRAIN REPLAY","OMNIHAND 3   /   TRAIN REPLAY"))
        color = (255,120,100) if phase.startswith("FAIL") else (83,242,196)
        label(18,558,phase,color,.65)
        label(300,558,f"{len(snap.points)} contacts   |   peak overlap {worst*1000:.3f} / 0.500 mm")
        label(660,67,"RGB   /   OBJECT + TARGET",(83,242,196))
        label(655,523,"Thumb",(33,242,255))
        label(755,523,"Other contacts",(255,227,31))
        self.write(img)
        return True


def export(task,path,play):
    import subprocess
    pipeline = ("gst-launch-1.0 -q fdsrc ! rawvideoparse format=rgb width=960 height=576 framerate=21/1 "
                "! videoconvert ! vp8enc deadline=1 threads=3 target-bitrate=2400000 ! webmmux ! filesink")
    proc = subprocess.Popen(pipeline.split()+["location="+str(path)],stdin=subprocess.PIPE)
    task.write = lambda img: proc.stdin.write(img.tobytes())
    try:
        play(task)
    finally:
        proc.stdin.close()
        proc.wait()
        task.render.close()
        task.camera.close()


if __name__=="__main__":
    export(Recorder(),OUT/"wide.webm",lambda task: replay_samples(task,True))
