set -e
until grep -q 'Training complete' training.log;do sleep 2; done
python3 audit.py
bash sim.sh movie.py >movie.log 2>&1
cat movie.log
