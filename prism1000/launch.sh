cd "$(dirname "$0")/../lift_gate" || exit 1
export LP_NUM_THREADS=1 MALLOC_ARENA_MAX=2
for n in 0 1 2 3 4 5; do
 for kind in MLP JEPA; do
 bash run.sh ../prism1000/run.py "$kind" "$n" >>../prism1000/$kind/$n.log 2>&1 &
 done
done
wait
