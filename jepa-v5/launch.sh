#!/bin/bash
cd "$(dirname "$0")"
exec bash sim.sh simulate.py >simulation.log 2>&1
