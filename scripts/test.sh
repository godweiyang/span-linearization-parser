#!/usr/bin/env bash
# Evaluate a trained parser on the PTB test split via EVALB.
set -euo pipefail

cd "$(dirname "$0")/.."

python3 -m span_parser.cli test \
    --dataset ptb \
    --test-ptb-path ./data/ptb/23.auto.clean \
    --embedding-path ./data/glove/glove.gz \
    --model-path-base ./models/single_model_best_dev=91.46.pt
