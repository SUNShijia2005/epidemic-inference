#!/bin/bash
# Everything for the two-age model (results_age/PROTOCOL.md). Two lanes, one per processor core. Run from the project root; after an interruption run it again:
# finished steps are skipped and trainings continue where they stopped.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; I=results_age/identifiability_20261226; V=results_age/vae_20261226; M=results_age/build_marks; mkdir -p $M $V $I; say() { echo "[$(TZ=America/New_York date +%H:%M:%S)] $1"; }
step() { [ -f "$M/$1" ] && return; say "$1"; local n=$1 log=$2; shift 2; "$@" > "$log" 2>&1 && touch "$M/$n" || say "FAILED: see $log"; }
train() { [ -f $V/$1_seed$2/complete.json ] && return; say "training $1 $2"; python3 src/train_age_vae.py $1 --seed $2 --out $1_seed$2 --threads 1 --resume >> $V/$1_seed$2.log 2>&1 && say "finished $1 $2" || say "FAILED training $1 $2"; }
step hmc $I/hmc.log python3 src/age_identifiability.py data hmc; step summary $I/summary.log python3 src/age_identifiability.py summary
( train G 4101; train GD 4202 ) & lane=$!
train GD 4201
step scores $I/scores.log python3 src/age_identifiability.py scores
step fisher $I/fisher.log python3 src/age_identifiability.py fisher
step noage $I/noage.log python3 src/age_identifiability.py noage
step check_hmc $I/check_hmc.txt python3 tests/check_age_hmc.py
while [ ! -f $V/G_seed4101/complete.json ]; do sleep 5; done
step vae $V/vae.log python3 src/age_compare.py vae
step extra $V/extra.log python3 src/age_compare.py extra
say "main results ready"
train GD 4203; wait $lane; step vae_seeds $V/vae_seeds.log python3 src/age_compare.py vae
step timing $V/timing.log env OMP_NUM_THREADS=2 python3 src/age_compare.py timing
say "ALL DONE"
