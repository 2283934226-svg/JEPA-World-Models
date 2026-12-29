cd "$(dirname "$0")/../lift_gate" || exit 1
GROUP=train bash run.sh ../candidates4/watch.py
