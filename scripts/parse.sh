#!/usr/bin/env bash
# Parse raw sentences (one per line, whitespace-tokenized) into constituent trees.
set -euo pipefail

cd "$(dirname "$0")/.."

python3 -m span_parser.cli parse \
    --dataset ptb \
    --save-per-sentences 1000 \
    --eval-batch-size 50 \
    --input-path input_s.txt \
    --output-path-synconst output_synconst.txt \
    --embedding-path ./data/glove/glove.gz \
    --model-path-base ./models/joint_bert_dev=95.55_devuas=96.67_devlas=94.86.pt
