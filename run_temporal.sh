#!/bin/bash

# Marks the start of this run, to find the experiment directory it creates.
stamp=$(mktemp)

python pipeline_temporal.py --loops 5 --qat --convert both --tile 80 --tile-float 60 \
    --ch 64 --wide-low --scaling '2' --encoders '1 3' --cand 0.25 \
    --train-args '--patch-size 256 --batch-size 8 --filter !office_wobble_0 !office_global_1' \
    --test-clips office_global_1 office_wobble_0 cabinet_D65_100_local_0 cabinet_D50_36_static_0 \
    || exit 1

# Hailo: convert the selected QAT checkpoint to a .hef for the Hailo-8L (80x484
# tiles, all calibration tiles, 4 weight groups, 16-bit outputs; see
# hailo_plan.md), then score it closed loop in the emulator on the two test
# clips (results in hailo/scores/<name>).
E=$(find experiments -mindepth 1 -maxdepth 1 -type d -newer "$stamp" | sort | tail -1)
rm -f "$stamp"
[[ -n "$E" ]] || { echo "No new experiment directory found"; exit 1; }
CKPT="$E/qat_best.pth"
[[ -f "$CKPT" ]] || CKPT="$E/float_best.pth"
NAME="$(basename "$E")_$(basename "$CKPT" .pth)_80x484_g4"

venv_hailo/bin/python hailo_convert.py "$CKPT" --compile --quant-groups 4 --name "$NAME" \
    > "hailo/convert_$NAME.log" 2>&1 || { tail "hailo/convert_$NAME.log"; exit 1; }
grep -E "input layers|SDK_QUANTIZED|Throughput|Number of Contexts|wrote .*hef" "hailo/convert_$NAME.log"
./hailo_score.sh "$NAME" "$CKPT" --har "hailo/${NAME}_quantized.har"
