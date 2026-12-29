cd "$(dirname "$0")/../lift_gate" || exit 1
export GROUP=train LP_NUM_THREADS=1
for i in {0..11};do bash run.sh ../counter3/extra.py "$i" >../counter3/extra_job$i.log 2>&1 & done
wait
