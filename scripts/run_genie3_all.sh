#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate genie3
SETS="mESC_nonspecific_chipseq_500 mESC_specific_chipseq_500 mESC_string_500
mHSC-L_nonspecific_chipseq_500 mHSC-L_nonspecific_chipseq_tf500 mHSC-L_specific_chipseq_500
mHSC-L_specific_chipseq_tf500 mHSC-L_string_500 mHSC-L_string_tf500
mESC_nonspecific_chipseq_1000 mESC_specific_chipseq_1000 mESC_string_1000 mESC_string_tf1000
mHSC-L_nonspecific_chipseq_1000 mHSC-L_nonspecific_chipseq_tf1000 mHSC-L_specific_chipseq_1000
mHSC-L_specific_chipseq_tf1000 mHSC-L_string_1000 mHSC-L_string_tf1000"
for SEED in 42 1 2; do
  echo "===== SEED $SEED ====="
  for N in $SETS; do
    python ~/grn_benchmark/run_genie3.py --dataset $N --seed $SEED --trees 500 2>&1 | tail -1
  done
done
echo "ALL DONE"
