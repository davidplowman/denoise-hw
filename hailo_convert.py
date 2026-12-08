#!/usr/bin/env python3
"""Convert a temporal DenoiseNet checkpoint to a Hailo HEF (Hailo-8L).

Run with venv_hailo/bin/python (the Dataflow Compiler 3.33.1 lives there; it
matches the Pi's HailoRT 4.23). See hailo_plan.md.

As for convert_temporal.py, only the network's core is converted, at the
size of one tile:

    inputs:  x     (1, 16, h, w)  sqrt of the noisy frame, packed and normalised
             prev  (1, 16, h, w)  the previous result, still square-rooted
                                  (zeros on frame 0)
    outputs: r     (1, 16, h, w)  the residual
             a     (1, 1, h, w)   the alpha logit

all in the network's square-rooted space, the host doing the skip add,
clamp, sigmoid and blend in float (convert_temporal.host_step). The ONNX
export is NCHW; the Hailo's own tensors are NHWC.

Steps, each building on the previous:
  1. export the core to ONNX at --tile-height x --tile-width (packed pixels);
  2. parse it for hailo8l into a .har, and check the float emulator
     (SDK_NATIVE) against PyTorch on real tiles;
  3. with --compile: calibrate on closed-loop (x, prev) tiles from the float
     model, optimise (quantise) at --opt-level, compile the .hef and write
     the profiler's report.

With --compile, the model script puts a normalisation (divide by 255) at the
start of the network, so the HEF's inputs are plain uint8 round(255 * v),
v being the [0, 1] square-rooted value, with a fixed scale; calibration
data is given in that 0..255 domain.

Example:
    venv_hailo/bin/python hailo_convert.py \\
        experiments/64_2e12_c0.25_gc8_20261020-1718/qat_best.pth --compile
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import synthetic_noise
from dataset_temporal import frame_paths
from denoisenet_temporal import DenoiseNet, check_checkpoint, space_to_depth, to_net
from dng import DNG

# TF32 on the GPU makes the emulators' float convolutions differ from
# PyTorch's by ~1e-3 relative; turn it off so the comparisons are exact.
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

_SENSOR_NAME = "imx662"
_RAW_WIDTH = 1936
_RAW_HEIGHT = 1096

# a mix of static, global, local and wobbling motion, none of them test clips
_CALIB_CLIPS = ["office_static_0", "study_global_1", "hand_local_0", "office_wobble_0",
                "window_local_0", "chart_local_0", "colour_stripes_static_0", "lab_wobble_0"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert a temporal DenoiseNet checkpoint "
                                            "to a Hailo HEF.")
    p.add_argument("pth_file", type=Path, help="checkpoint (.pth); a QAT checkpoint's "
                                              "float weights are used")
    p.add_argument("--tile-height", type=int, default=80, help="tile rows, packed pixels "
                                                               "(default: %(default)s)")
    p.add_argument("--tile-width", type=int, default=484, help="tile columns, packed pixels "
                                                               "(default: %(default)s)")
    p.add_argument("--hw-arch", default="hailo8l", help="(default: %(default)s)")
    p.add_argument("--output-dir", type=Path, default=Path("hailo"),
                   help="(default: %(default)s)")
    p.add_argument("--name", default=None,
                   help="base name of the outputs (default: <experiment>_<checkpoint>_"
                        "<h>x<w>)")
    p.add_argument("--dataset", default="/opt/datasets/IMX662_temporal", metavar="ROOT")
    p.add_argument("--check-clip", default="cabinet_D65_100_local_0",
                   help="clip for the emulator check (default: %(default)s)")
    p.add_argument("--check-frames", type=int, default=4,
                   help="frames of --check-clip to check (default: %(default)s)")
    p.add_argument("--optimize", action="store_true",
                   help="also optimise (quantise), writing the quantised .har")
    p.add_argument("--compile", action="store_true",
                   help="also (with --optimize implied) compile to a .hef, and profile it")
    p.add_argument("--calib-clips", nargs="+", default=_CALIB_CLIPS,
                   help="clips to calibrate on; the test clips are left out "
                        "(default: %(default)s)")
    p.add_argument("--calib-gains", nargs="+", type=float, default=[32.0, 64.0, 128.0, 192.0])
    p.add_argument("--calib-frames", type=int, default=8,
                   help="frames of each clip, from frame 0 (default: %(default)s)")
    p.add_argument("--opt-level", type=int, default=2,
                   help="optimization_level, 0-4 (default: %(default)s)")
    p.add_argument("--compression-level", type=int, default=0,
                   help="compression_level, 0-5 (default: %(default)s)")
    p.add_argument("--output-bits", type=int, choices=[8, 16], default=16,
                   help="precision of the two output layers (default: %(default)s)")
    p.add_argument("--no-compiler-max", dest="compiler_max", action="store_false",
                   help="compile with the default compiler_optimization_level, not max "
                        "(much faster to compile, much slower to run)")
    p.add_argument("--alloc-timeout", type=int, default=None, metavar="S",
                   help="give up each mapping attempt after S seconds (allocator_param "
                        "timeout). compiler_optimization_level=max steps the resource "
                        "target down from 120%%, and on hailo8 each failed step otherwise "
                        "runs ~8 min; 90 is plenty for the step that succeeds")
    p.add_argument("--auto-reshapes", default="disabled",
                   choices=["disabled", "allowed", "best_effort"],
                   help="the allocator's automatic_reshapes. disabled (the default) leaves "
                        "every input and output stream in the chip's native NHCW order, "
                        "which denoise_hailo.cpp expects; allowed lets the compiler add "
                        "on-chip reshapes to FCR where it judges them free (it does on "
                        "Hailo-8/8L, only partly on Hailo-10H)")
    p.add_argument("--recompile", type=Path, default=None, metavar="QUANTIZED_HAR",
                   help="only compile this already-optimised .har (with the compiler "
                        "options given here), so the quantisation is unchanged")
    p.add_argument("--all-16bit", action="store_true",
                   help="quantise the whole network to 16 bits (a16_w16)")
    p.add_argument("--a16-layers", nargs="+", default=[], metavar="LAYER",
                   help="quantise these layers (bare HN names, e.g. conv10) to 16 bits")
    p.add_argument("--quant-groups", type=int, default=1, choices=[1, 2, 3, 4],
                   help="weight quantisation groups for the plain conv layers that "
                        "allow them (not depthwise, conv-and-add or output convs)")
    p.add_argument("--calibset-size", type=int, default=None,
                   help="tiles used for calibration (default: all; the DFC's own default is 64)")
    p.add_argument("--calib-every", type=int, default=1,
                   help="take calibration tiles from every Nth frame (the model still "
                        "runs on all of them, closed loop)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# PyTorch side

def load_model(path: Path) -> tuple[DenoiseNet, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    check_checkpoint(ckpt, str(path))
    extra = {k: ckpt[k] for k in ("state_ch", "feed_image", "state_gated", "blend_output",
                                  "gate_clamp", "wide_low", "shift_step", "shift_grid")
             if k in ckpt}
    model = DenoiseNet(ch=ckpt.get("ch"), scaling_factors=ckpt.get("scaling_factors"),
                       num_encoders=ckpt.get("num_encoders"), **extra)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    assert model.feed_image and model.blend_output and not model.state_ch \
        and not model.shift_step, "only feed_image + blend_output models, no state or shifts"
    return model, ckpt


class CoreNCHW(nn.Module):
    """DenoiseNet.core as a module: (x, prev) -> (r, alpha_logit), NCHW."""

    def __init__(self, net: DenoiseNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor, prev: torch.Tensor):
        return self.net.core(x, prev)


def export_onnx(model: DenoiseNet, h: int, w: int, path: Path) -> None:
    core = CoreNCHW(model).eval()
    example = (torch.rand(1, 16, h, w), torch.rand(1, 16, h, w))
    torch.onnx.export(core, example, str(path), input_names=["x", "prev"],
                      output_names=["r", "a"], opset_version=13, dynamo=False)


def _pack(bayer: np.ndarray, white_level: float) -> torch.Tensor:
    """(H, W) raw Bayer -> (1, 16, H/4, W/4) packed, normalised (as test_temporal)."""
    img = bayer.astype(np.float32)
    ch = np.stack([img[0::2, 0::2], img[0::2, 1::2],
                   img[1::2, 0::2], img[1::2, 1::2]], axis=0)
    return space_to_depth(torch.from_numpy(ch / white_level).unsqueeze(0).float(), 2)


def clip_frames(clip_dir: Path, gain: float, count: int, seed: int):
    """Yield (x, gt) packed and normalised for the first count frames, with
    synthetic noise at gain, as convert_temporal._clip_frames."""
    paths = frame_paths(clip_dir)[:count]
    if not paths:
        sys.exit(f"error: no frames found in {clip_dir}")
    rng = np.random.default_rng(seed)
    target_black = synthetic_noise.black_level(gain)
    defects = None
    for dp in paths:
        d = DNG(str(dp), sensor_name=_SENSOR_NAME)
        bayer = d.bayer[:_RAW_HEIGHT, :_RAW_WIDTH]
        if defects is None:
            defects = synthetic_noise.make_defect_map(shape=bayer.shape, seed=seed)
        pixel = bayer.astype(np.float32) - d.black_level + target_black
        noisy = synthetic_noise.add_noise(pixel, gain, rng, defects)
        gt = np.clip(pixel, 0, d.white_level)
        yield _pack(noisy, d.white_level), _pack(gt, d.white_level)


def layout_axis(frame: int, tile: int, min_overlap: int = 4):
    """The device's tile layout along one axis, as denoise_bstm.cpp's
    layoutAxis: returns (starts, weights), starts being the tiles' first
    positions (even, but the last, which ends flush with the frame) and
    weights a (tiles, frame) array of each tile's cross-fade weight at each
    position (0 outside it), summing to 1 at every position."""
    if frame <= tile:
        return [0], np.ones((1, frame), np.float32)
    last, max_step = frame - tile, tile - min_overlap
    count = (frame - min_overlap + max_step - 1) // max_step
    while True:
        starts = [last if i + 1 == count else 2 * int(_round_half_away(i * last / (count - 1) / 2))
                  for i in range(count)]
        if all(b - a <= max_step for a, b in zip(starts, starts[1:])):
            break
        count += 1
    weight = np.zeros((count, frame), np.float32)
    tile_of = np.zeros(frame, np.int64)
    w_first = np.ones(frame, np.float32)
    p = 0
    for i in range(count - 1):
        end = starts[i] + tile
        overlap = end - starts[i + 1]
        n = min(overlap, starts[i + 1] - starts[i])
        start = max(starts[i + 1] + (overlap - n) // 2, p)
        n = min(n, end - start)
        tile_of[p:start] = i
        p = start
        for j in range(n):
            tile_of[p] = i
            w_first[p] = 1.0 - (j + 0.5) / n
            p += 1
    tile_of[p:] = count - 1
    for q in range(frame):
        weight[tile_of[q], q] = w_first[q]
        if w_first[q] < 1.0:
            weight[tile_of[q] + 1, q] = 1.0 - w_first[q]
    return starts, weight


def _round_half_away(v: float) -> float:
    """std::lround's rounding (half away from zero), for v >= 0."""
    return float(np.floor(v + 0.5))


def tile_starts(full: int, tile: int) -> list[int]:
    return layout_axis(full, tile)[0]


def closed_loop_tiles(model: DenoiseNet, dataset: str, clips: list[str], gains: list[float],
                      frames: int, seed: int, h: int, w: int, every: int = 1):
    """Yield (x, prev) NCHW tiles, in the network's (sqrt) space, from running
    the float model closed-loop over full frames, so prev is the model's own
    previous result (zeros on frame 0), as on the device."""
    for clip in clips:
        for gain in gains:
            prev = None
            for i, (x, _) in enumerate(clip_frames(Path(dataset) / clip, gain, frames, seed)):
                xs = to_net(x)
                ps = to_net(prev) if prev is not None else torch.zeros_like(x)
                if i % every == 0:
                    for y0 in tile_starts(x.shape[2], h):
                        for x0 in tile_starts(x.shape[3], w):
                            yield (xs[:, :, y0:y0 + h, x0:x0 + w],
                                   ps[:, :, y0:y0 + h, x0:x0 + w])
                with torch.no_grad():
                    prev, _ = model(x, prev)


# ---------------------------------------------------------------------------
# Hailo side

def input_layer_names(runner) -> dict[str, str]:
    """ONNX input name ("x", "prev") -> Hailo input layer name."""
    hn = runner.get_hn_dict()
    names = {}
    for lname, layer in hn["layers"].items():
        if layer["type"] == "input_layer":
            orig = layer.get("original_names", [])
            for o in ("x", "prev"):
                if o in orig:
                    names[o] = lname
    if set(names) != {"x", "prev"}:
        sys.exit(f"error: couldn't match the HAR's input layers to x and prev: {names}")
    return names


def output_order(runner, results: list, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Pick r (16 channels) and a (1 channel) out of the emulator's outputs."""
    outs = results if isinstance(results, (list, tuple)) else [results]
    r = next(o for o in outs if o.shape[-1] == 16)
    a = next(o for o in outs if o.shape[-1] == 1)
    return r, a


def nhwc(t: torch.Tensor) -> np.ndarray:
    return t.permute(0, 2, 3, 1).contiguous().numpy()


def emulate(runner, context, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
    from hailo_sdk_client import InferenceContext  # noqa: F401
    with runner.infer_context(context) as ctx:
        return runner.infer(ctx, inputs)


def check_emulator(runner, model: DenoiseNet, args, names: dict[str, str],
                   quantized: bool = False) -> None:
    """The emulator vs PyTorch, on tiles of the check clip (closed loop through
    the float model, so this is a single-step check): the float emulator
    (SDK_NATIVE) on the parsed model, or with quantized the quantised one
    (SDK_QUANTIZED), whose inputs are in the 0..255 domain of the model
    script's normalisation."""
    from hailo_sdk_client import InferenceContext
    h, w = args.tile_height, args.tile_width
    tiles = list(closed_loop_tiles(model, args.dataset, [args.check_clip], [64.0],
                                   args.check_frames, args.seed, h, w))
    xs = torch.cat([t[0] for t in tiles])
    ps = torch.cat([t[1] for t in tiles])
    with torch.no_grad():
        r_ref, a_ref = (nhwc(v) for v in model.core(xs, ps))
    context = InferenceContext.SDK_QUANTIZED if quantized else InferenceContext.SDK_NATIVE
    feed = (lambda v: np.round(v * 255.0)) if quantized else (lambda v: v)
    res = emulate(runner, context, {names["x"]: feed(nhwc(xs)), names["prev"]: feed(nhwc(ps))})
    r, a = output_order(runner, res, h, w)
    what = "SDK_QUANTIZED" if quantized else "SDK_NATIVE"
    for name, got, ref in (("residual", r, r_ref), ("alpha logit", a, a_ref)):
        d = np.abs(got - ref)
        print(f"{what} vs PyTorch on {len(tiles)} tiles, {name}: max |diff| {d.max():.3g}, "
              f"rms {np.sqrt(np.mean(d ** 2)):.3g} (peak {np.abs(ref).max():.3g}, "
              f"rms {np.sqrt(np.mean(ref ** 2)):.3g})")


def compile_lines(args) -> list[str]:
    """The model script's compiler (not quantisation) commands."""
    lines = []
    if args.compiler_max:
        # the default gives every layer one subcluster, so the slowest ones
        # (the full-resolution depthwise convs) limit the rate
        lines.append("performance_param(compiler_optimization_level=max)")
    if args.alloc_timeout:
        lines.append(f"allocator_param(timeout={args.alloc_timeout})")
    if args.auto_reshapes != "allowed":
        # without the automatic reshapes every input and output stream is the
        # chips' native NHCW, the same on Hailo-8/8L and Hailo-10H
        lines.append(f"allocator_param(automatic_reshapes={args.auto_reshapes})")
    return lines


def model_script(runner, names: dict[str, str], args, calibset_size: int) -> str:
    hn = runner.get_hn_dict()
    # the script language wants bare layer names and literal lists
    outputs = [n.split("/")[-1] for n, l in hn["layers"].items() if l["type"] == "output_layer"]
    zeros, scale = ", ".join(["0.0"] * 16), ", ".join(["255.0"] * 16)
    lines = [f"norm_x = normalization([{zeros}], [{scale}], {names['x'].split('/')[-1]})",
             f"norm_prev = normalization([{zeros}], [{scale}], {names['prev'].split('/')[-1]})",
             f"model_optimization_flavor(optimization_level={args.opt_level}, "
             f"compression_level={args.compression_level})",
             f"model_optimization_config(calibration, calibset_size={calibset_size})"]
    lines += compile_lines(args)
    if args.all_16bit:
        lines.append("model_optimization_config(compression_params, auto_16bit_weights_ratio=1)")
    if args.output_bits == 16:
        lines += [f"quantization_param({o}, precision_mode=a16_w16)" for o in outputs]
    lines += [f"quantization_param({l}, precision_mode=a16_w16)" for l in args.a16_layers]
    if args.quant_groups > 1:
        layers = hn["layers"]
        def plain(name: str) -> bool:
            # not fused into a conv-and-add (its only consumer an ew_add) and
            # not an output conv
            outs = [layers[o]["type"] for o in layers[name]["output"]]
            return outs != ["ew_add"] and "output_layer" not in outs
        convs = [n.split("/")[-1] for n, l in layers.items() if l["type"] == "conv" and plain(n)]
        lines += [f"quantization_param({c}, quantization_groups={args.quant_groups})"
                  for c in convs]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    h, w = args.tile_height, args.tile_width
    model, ckpt = load_model(args.pth_file)
    if args.name is None:
        args.name = (f"{args.pth_file.parent.name}_{args.pth_file.stem}_{h}x{w}"
                     f"_o{args.opt_level}{'_a16' if args.all_16bit else ''}"
                     f"{''.join('_' + l for l in args.a16_layers)}"
                     f"_out{args.output_bits}")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    print(f"checkpoint {args.pth_file} ({'QAT, using its float weights' if ckpt.get('qat') else 'float'})")

    if args.recompile:
        from hailo_sdk_client import ClientRunner
        runner = ClientRunner(har=str(args.recompile))
        if runner.hw_arch != args.hw_arch:
            sys.exit(f"error: {args.recompile} is for {runner.hw_arch}, not --hw-arch {args.hw_arch}")
        script = "\n".join(compile_lines(args)) + "\n"
        print(f"recompiling {args.recompile}, model script:\n" + script)
        # replaces the script; the quantisation is already in the .har
        runner.load_model_script(script)
        compile_and_profile(runner, out, args.name)
        return

    onnx_path = out / f"{args.name}.onnx"
    export_onnx(model, h, w, onnx_path)
    print(f"wrote {onnx_path}")

    from hailo_sdk_client import ClientRunner
    runner = ClientRunner(hw_arch=args.hw_arch)
    runner.translate_onnx_model(str(onnx_path), "denoise",
                                net_input_shapes={"x": [1, 16, h, w], "prev": [1, 16, h, w]})
    names = input_layer_names(runner)
    print(f"input layers: {names}")
    har = out / f"{args.name}_parsed.har"
    runner.save_har(str(har))
    print(f"wrote {har}")
    check_emulator(runner, model, args, names)
    if not (args.optimize or args.compile):
        return

    t0 = time.time()
    tiles = list(closed_loop_tiles(model, args.dataset, args.calib_clips, args.calib_gains,
                                   args.calib_frames, args.seed, h, w, args.calib_every))
    # as the device will feed them: uint8 round(255 v)
    calib = {names["x"]: np.round(np.concatenate([nhwc(t[0]) for t in tiles]) * 255.0),
             names["prev"]: np.round(np.concatenate([nhwc(t[1]) for t in tiles]) * 255.0)}
    print(f"calibration: {len(tiles)} tiles ({time.time() - t0:.0f}s)")
    script = model_script(runner, names, args, min(args.calibset_size or len(tiles), len(tiles)))
    print("model script:\n" + script)
    runner.load_model_script(script)
    t0 = time.time()
    runner.optimize(calib)
    print(f"optimised in {time.time() - t0:.0f}s")
    runner.save_har(str(out / f"{args.name}_quantized.har"))
    check_emulator(runner, model, args, names, quantized=True)
    if not args.compile:
        return
    compile_and_profile(runner, out, args.name)


def compile_and_profile(runner, out: Path, name: str) -> None:
    t0 = time.time()
    hef = runner.compile()
    print(f"compiled in {time.time() - t0:.0f}s")
    hef_path = out / f"{name}.hef"
    hef_path.write_bytes(hef)
    runner.save_har(str(out / f"{name}_compiled.har"))
    print(f"wrote {hef_path}")
    try:
        report = runner.profile()
        (out / f"{name}_profile.json").write_text(json.dumps(report, indent=1, default=str))
        print(f"wrote {out / f'{name}_profile.json'}")
    except Exception as e:  # the profiler is a nice-to-have here
        print(f"profile failed: {e}")


if __name__ == "__main__":
    main()
