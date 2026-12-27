#!/bin/bash
# After household_queue.sh: trains the two-stage network for the original model (three seeds) and scores it.
cd "$(dirname "$0")"; export OMP_WAIT_POLICY=PASSIVE; O=../results_brownian/two_stage_vae_20261226
while pgrep -f household_queue.sh > /dev/null; do sleep 10; done
for s in 3101 3102 3103; do [ -f $O/seed$s/complete.json ] || { rm -rf $O/seed$s; python3 train_counts_vae.py --seed $s --out seed$s > $O/seed$s.log 2>&1; }; done
cd .. && python3 src/evaluate_counts_vae.py > results_brownian/two_stage_vae_20261226/scores.txt 2>&1
echo "[$(TZ=America/New_York date +%H:%M:%S)] COUNTS DONE"
