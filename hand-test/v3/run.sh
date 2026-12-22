#!/bin/bash
cd "$(dirname "$0")"
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
exec /home/user/mujoco/OmniHand/.venv/bin/python -u "$@"
