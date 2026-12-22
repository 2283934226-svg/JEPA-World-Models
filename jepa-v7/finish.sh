set -e
until test -s scores.csv; do sleep 2; done
python3 verify.py >audit.log
bash sim.sh movie.py >movie.log 2>&1
