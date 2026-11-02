#!/bin/bash
COMMON="--qat --loops 1 --force --ch 64 --encoders '1 2' --scaling '2' --cand 0.25 \
  --test-clips cabinet_D65_100_local_0 cabinet_D50_36_static_0"
MOTION="--motion-prob 0.5 --max-pan 16 --pan-jitter 2 --temporal-stride-max 2"

# 1. no blend, prev fed in, no state
#eval python pipeline_temporal.py $COMMON --train-args "'$MOTION'"

# 2. no blend, prev fed in, 16 gated state channels
eval python pipeline_temporal.py $COMMON --name 64_2e12_$(date +%Y%m%d-%H%M) \
  --train-args "'$MOTION'"
