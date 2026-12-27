set -e
for s in new old;do CATALOG=$s bash run.sh control.py >closed_$s.log 2>&1;done
echo 'Complete | paired replays | cyan thumb, yellow fingers | Q close' >status
