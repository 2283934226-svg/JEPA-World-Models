export CATALOG=new
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl OMP_NUM_THREADS=1
exec ../hand-test/env/bin/python -u "$@"
