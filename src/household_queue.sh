#!/bin/bash
# Runs everything after the HMC runs, one job at a time (two cores). Safe to start again: finished parts are skipped.
cd "$(dirname "$0")"; export OMP_WAIT_POLICY=PASSIVE; V=../results_household/vae_20261226; I=../results_household/identifiability_20261226
while pgrep -f "household_identifiability.py hmc|household_compare.py abc" > /dev/null; do sleep 5; done
step() { echo "[$(TZ=America/New_York date +%H:%M:%S)] $*"; "$@" || echo "FAILED: $*"; }
[ -f $I/posteriors.npz ] || step python3 household_identifiability.py summary
[ -f $I/results.json ] || { step python3 household_identifiability.py scores; step python3 plot_household_identifiability.py; }
train() { [ -f $V/$1_seed$2/complete.json ] || { rm -rf $V/$1_seed$2; step python3 train_household_vae.py $1 --seed $2 --out $1_seed$2 > $V/$1_seed$2.log 2>&1; }; }
train A 2101; train D 2401
[ -f $V/abc_scores.npz ] || step python3 household_compare.py abc
train B 2201; train C 2301
step python3 household_compare.py vae
[ -f $V/extra.npz ] || step python3 household_compare.py extra
[ -f $V/timing.json ] || step python3 household_compare.py timing
train D 2402; train A 2102; train D 2403; train A 2103
step python3 household_compare.py vae
cd .. && [ -f results_household/vae_20261226/check_hmc.txt ] || { step python3 tests/check_household_hmc.py 3000 > results_household/vae_20261226/check_hmc.tmp 2>&1; mv results_household/vae_20261226/check_hmc.tmp results_household/vae_20261226/check_hmc.txt; }
echo "[$(TZ=America/New_York date +%H:%M:%S)] ALL DONE"
