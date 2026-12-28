set -e
for s in 2701 2702 2703; do bash run.sh goals.py "$s" >"fit_$s.log" 2>&1 & done
wait
test "$(ls multi_*.pt one_*.pt | wc -l)" = 12
