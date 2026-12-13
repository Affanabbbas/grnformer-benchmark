#!/bin/bash
G=~/Downloads/GRNformer-GRNFormerv1.0.2-manuscript-archive/aghktb-GRNformer-18c797c
R=~/Downloads/GRNformer_eval_resources_v1.0.2
O=~/grn_benchmark/results/grnformer; mkdir -p $O
cd $G
for f in $R/standardized_benchmark_splits/master_test_splits/master_test_*.csv; do
  N=$(basename $f .csv); N=${N#master_test_}
  [ -f $O/${N}_metrics.json ] && { echo "skip $N"; continue; }
  echo "=== $N ==="
  python ~/grn_benchmark/prepare_data.py $N
  D=~/grn_benchmark/data/$N
  rm -rf $D/processed $D/raw
  python eval_grn_custom.py --exp_file $D/ExpressionData.csv --tf_file $D/TFs.csv \
    --net_file $D/test_positives.csv --output_file $O/$N.csv \
    --ckpt_path "Trainings/GRNFormer_epoch=26_valid_loss=0.645546.ckpt" \
    --coexpression_threshold 0.1 --max_subgraph_size 100 > $O/${N}_log.txt 2>&1 || { echo "FAILED $N"; continue; }
  python scripts/general_grn_evaluation.py --positives $f \
    --clean_negatives $R/Clean_negative_pool/clean_evaluation_pool_all_pairs_$N.csv \
    --predictions $O/$N.csv --expression $D/ExpressionData.csv --tfs $D/TFs.csv \
    --covered_edges $O/${N}_covered_edges.csv --sampled_neg_ratio 1.0 --epr_k 10,50,100 \
    --output_json $O/${N}_metrics.json > /dev/null 2>&1 || echo "EVAL FAILED $N"
done
