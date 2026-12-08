#!/bin/bash
# Score one converted variant on the test clips, closed loop, as the device
# runs it: hailo_eval.py (venv_hailo) runs it and saves the outputs, then
# test_temporal.py --replay (venv) scores them on the usual metrics.
#
#   ./hailo_score.sh NAME CHECKPOINT [hailo_eval.py args...]
#
# e.g. ./hailo_score.sh qat_o2 experiments/X/qat_best.pth --har hailo/X_quantized.har
# CHECKPOINT is only used for test_temporal.py's bookkeeping. Results go to
# hailo/scores/NAME/ (summary.json per clip plus logs); the large replay files
# go to ${REPLAY_ROOT:-/tmp/hailo_replay}/NAME and are deleted afterwards.
# HAILO_VENV (default venv_hailo) picks the DFC venv, e.g. venv_hailo10 for hailo10h.
set -e
name=$1; ckpt=$2; shift 2
cd "$(dirname "$0")"
out=hailo/scores/$name
replay=${REPLAY_ROOT:-/tmp/hailo_replay}/$name
mkdir -p "$out"
${HAILO_VENV:-venv_hailo}/bin/python hailo_eval.py "$@" --replay-dir "$replay" \
    --summary-json "$out/linear.json" > "$out/eval.log" 2>&1 || { tail "$out/eval.log"; exit 1; }
for clip in cabinet_D65_100_local_0 cabinet_D50_36_static_0; do
    venv/bin/python test_temporal.py "$clip" --checkpoint "$ckpt" --gain 64.0 --seed 0 \
        --change-threshold 0.05 --replay "$replay/$clip" --output "$replay/png/$clip" \
        --summary-json "$out/$clip.json" > "$out/$clip.log" 2>&1 || { tail "$out/$clip.log"; exit 1; }
done
rm -rf "$replay"
venv/bin/python - "$out" "$name" <<'EOF'
import json, sys
out, name = sys.argv[1:]
lin = json.load(open(f"{out}/linear.json"))["clips"]
row = []
for c in ("cabinet_D65_100_local_0", "cabinet_D50_36_static_0"):
    t = json.load(open(f"{out}/{c}.json"))["outputs"]["temporal"]
    row.append(t)
psnr = sum(t["psnr"] for t in row) / 2
ssim = sum(t["ssim"] for t in row) / 2
f0 = sum(t["frame0_psnr"] for t in row) / 2
flick = sum(t["flicker"] for t in row) / 2
linear = sum(v["psnr_linear"] for v in lin.values()) / 2
print(f"{name:28s} PSNR {psnr:6.2f}  SSIM {ssim:.4f}  changed {row[0].get('changed_psnr', float('nan')):6.2f}  "
      f"frame0 {f0:6.2f}  flicker {flick:.5f}  per clip {row[0]['psnr']:.2f} {row[1]['psnr']:.2f}  "
      f"linear {linear:.3f}")
EOF
