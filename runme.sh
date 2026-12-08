#!/bin/bash
# Train from scratch (3 float loops, no motion augmentation or compensation),
# QAT fine-tune the best loops and keep the best, convert to fp32 and int8
# .tflite, then compile a Hailo .hef from the QAT model.
#
# HAILO_VENV picks the Dataflow Compiler (default venv_hailo). A DFC 3.x
# targets HAILO_ARCH (default hailo8l, or hailo8); DFC 5.x targets hailo10h.
#
#   ./runme.sh                               # Hailo-8L
#   HAILO_ARCH=hailo8 ./runme.sh             # Hailo-8
#   HAILO_VENV=venv_hailo10 ./runme.sh       # Hailo-10H
set -e
cd "$(dirname "$0")"

NAME=64_2e12_c0.25_$(date +%Y%m%d-%H%M)
E=experiments/$NAME

# pipeline_temporal.py does the float training, the QAT fine-tune and the
# conversion, writing fp32 and int8 .tflite files (in $E) that can be used
# with the Brainstorm.
python pipeline_temporal.py --name "$NAME" --loops 3 --qat --convert both \
    --tile 80 --tile-float 60 --ch 64 --encoders '1 2' --scaling '2' --cand 0.25 \
    --test-clips cabinet_D65_100_local_0 cabinet_D50_36_static_0

# Everything below is for the Hailo conversion.
HAILO_VENV=${HAILO_VENV:-venv_hailo}
DFC=$("$HAILO_VENV/bin/python" -c \
    "from importlib.metadata import version; print(version('hailo_dataflow_compiler'))")
case $DFC in
    3.*) ARCH=${HAILO_ARCH:-hailo8l}; EXTRA=() ;;
    5.*) ARCH=hailo10h; EXTRA=(--alloc-timeout 30) ;;
    *)   echo "Unknown DFC version $DFC in $HAILO_VENV"; exit 1 ;;
esac
echo "Hailo: DFC $DFC in $HAILO_VENV, compiling for $ARCH"

CKPT=$E/qat_best.pth
[[ -f $CKPT ]] || CKPT=$(ls "$E"/qat_loop*/model.pth | head -1)  # (only one QAT succeeded)
HNAME=${NAME}_qat_best_80x484_g4_$ARCH
mkdir -p hailo
"$HAILO_VENV/bin/python" hailo_convert.py "$CKPT" --compile --quant-groups 4 \
    --hw-arch "$ARCH" --name "$HNAME" "${EXTRA[@]}" \
    > "hailo/convert_$HNAME.log" 2>&1 || { tail "hailo/convert_$HNAME.log"; exit 1; }
grep -E "SDK_QUANTIZED|Throughput|wrote .*hef" "hailo/convert_$HNAME.log"
cp "hailo/$HNAME.hef" "$E/"  # alongside the .tflite files
echo "copied hailo/$HNAME.hef to $E/"
