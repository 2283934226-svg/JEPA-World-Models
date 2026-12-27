cd "$(dirname "$0")"
export CATALOG=${1:-new}
exec bash run.sh live.py
