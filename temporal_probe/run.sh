cd "$(dirname "$0")/../lift_gate" || exit 1
export GROUP=train LP_NUM_THREADS=1
for i in {0..7}; do bash run.sh ../temporal_probe/collect.py "$i" >../temporal_probe/worker$i.log 2>&1 & done
wait
