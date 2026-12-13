#!/bin/bash
# usage: run_autogern_sets.sh NNEG SET1 SET2 ...
source ~/miniconda3/etc/profile.d/conda.sh && conda activate autogern
NNEG=$1; shift
A=~/grn_benchmark/AutoGERN_zenodo/JChander-AutoGERN-1332656; O=~/grn_benchmark/results/autogern; mkdir -p $O
cd $A
for N in "$@"; do
  python ~/grn_benchmark/autogern_convert.py $N $NNEG >> $O/convert_log.txt 2>&1
  for SEED in 42 1 2; do
    [ -f $O/${N}_s${SEED}_predictions.npy ] && { echo "skip $N s$SEED"; continue; }
    T=$(date +%s)
    PYTHONPATH=src:. python main_LP_hardsplit.py --dataset $N --seed $SEED > $O/${N}_s${SEED}_log.txt 2>&1 || { echo "FAILED $N s$SEED"; break; }
    cp log/$N/test_predictions.npy $O/${N}_s${SEED}_predictions.npy
    cp log/$N/test_labels.npy $O/${N}_s${SEED}_labels.npy
    python ~/grn_benchmark/score_autogern.py $N $O/${N}_s${SEED}_predictions.npy >> $O/scores.txt 2>&1
    echo "done $N s$SEED in $(( $(date +%s) - T ))s"
  done
done
echo "ALL DONE"
