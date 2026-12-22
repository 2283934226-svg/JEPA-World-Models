cd "$(dirname "$0")"
until grep -q 'Frozen epoch' fit.log;do sleep 1;done
exec bash run.sh online.py >unseen.log 2>&1
