set -eu
cd "$(dirname "$0")"
for seed in 2701 2702 2703; do
 export TRAIN_SEED=$seed
 bash run.sh "$1.py" > "$1_$seed.log" 2>&1
done
