set -e
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
../hand-test/env/bin/python -u fit.py
../hand-test/env/bin/python score.py
