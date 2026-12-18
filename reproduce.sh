#!/usr/bin/env bash
# Runs the tests and every experiment with the full configuration.
set -e
python -m pytest -q
for e in exp1 exp2 exp3 exp4 exp5 exp6; do
  python -m exp.$e
done
python -m exp.exp7 --full
