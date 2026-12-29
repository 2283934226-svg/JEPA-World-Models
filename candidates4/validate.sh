set -e
cd "$(dirname "$0")/../lift_gate"
export GROUP=train LP_NUM_THREADS=1
pids=()
for i in {0..11};do bash run.sh ../candidates4/validate.py "$i" "$@" >../candidates4/valjob$i.log 2>&1 & pids+=($!);done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1;done; exit "$rc"
