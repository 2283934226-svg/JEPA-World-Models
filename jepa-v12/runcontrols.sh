set -e
until grep -q 'train 1152 1152' progress.log;do sleep 2;done
bash sim.sh controls.py >controls.log
until grep -q 'test 288 288' progress.log;do sleep 2;done
bash sim.sh check.py >check.log
