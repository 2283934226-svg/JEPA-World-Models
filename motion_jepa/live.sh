cd "$(dirname "$0")"
export CATALOG=${1:-old}
exec bash run.sh live.py
