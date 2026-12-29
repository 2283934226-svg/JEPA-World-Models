cd "$(dirname "$0")/../lift_gate" || exit 1
export GROUP=train LP_NUM_THREADS=1
for i in {0..11};do bash run.sh ../collapse2/scenes.py "$i" >../collapse2/job$i.log 2>&1 & done
wait
