#!/bin/bash
# usage: hmc_part.sh exe in.bin outdir first stride last warmup draws seed step_scale   (one outbreak at a time, skips finished ones)
exe=$1; in=$2; out=$3; for ((i=$4;i<$6;i+=$5)); do f=$(printf %04d $i); [ -f $out/$f.bin ] && [ -f $out/$f.json ] || $exe $in $out $i $((i+1)) $7 $8 $9 ${10} || exit 1; done
