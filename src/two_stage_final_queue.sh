#!/bin/bash
# All final evaluations of the two-stage VAE, one after the other (results_brownian/two_stage_final_20261226/PROTOCOL.md). Run from the project root.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; O=results_brownian/two_stage_final_20261226
for k in test reference misspecification timing; do echo "[$(TZ=America/New_York date +%H:%M:%S)] $k"; python3 src/evaluate_two_stage_final.py $k > $O/$k.log 2>&1 || { echo "$k FAILED"; exit 1; }; done; echo "[$(TZ=America/New_York date +%H:%M:%S)] ALL DONE"
