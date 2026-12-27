set -e
bash run.sh live.py record >video.log 2>&1
gst-launch-1.0 -q filesrc location=new.webm ! matroskademux ! vp8dec ! fakesink
