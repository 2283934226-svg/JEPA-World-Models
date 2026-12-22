set -e
until grep -q 'result 2 ' training.log; do sleep 2;done
python3 report.py
bash sim.sh movie.py >movie.log 2>&1
cat movie.log
