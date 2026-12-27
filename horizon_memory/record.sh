set -e
python3 pairs.py "$1"
CATALOG=$1 bash run.sh live.py record >video_$1.log 2>&1
gst-launch-1.0 -q filesrc location=$1.webm ! matroskademux ! vp8dec ! fakesink
