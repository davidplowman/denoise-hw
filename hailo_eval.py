#!/usr/bin/env python3
"""Closed-loop evaluation of a converted temporal denoiser, as the device runs it.

Run with venv_hailo/bin/python. For each test clip, every frame gets the
same synthetic noise as test_temporal.py (same --gain and --seed), goes
through one of these "cores" (x, prev) -> (r, alpha_logit):

    --torch PTH          the PyTorch float model (DenoiseNet.core)
    --har HAR            a Hailo .har in the emulator: SDK_NATIVE if it's
                         only parsed, SDK_QUANTIZED once optimised (then fed
                         uint8 round(255 v), as the device will be)
    --tflite TFLITE      an int8 or fp32 .tflite from convert_temporal.py
                         (whole frame, the BSTM deployment)
    --device HEF         the compiled .hef on the Hailo itself, through
                         hailo_device.py on --pi over ssh (uint8 in, raw
                         uint16 out dequantised here); --compare-har HAR also
                         runs the emulator on the same tiles and reports the
                         difference in output steps

and the host step in float, feeding back its own result, exactly as
temporal_host.md. Unless --whole-frame (or --tflite, whose size is fixed),
the frame goes through the core as the device's overlapping tiles
(--tile-height x --tile-width, laid out as denoise_bstm.cpp's layoutAxis),
each tile's completed output cross-faded linearly across the overlaps:

    out = prev + sum_t w_t alpha_t (s_t - prev)     (first frame: sum_t w_t s_t)

It reports the mean linear PSNR in packed space (as convert_temporal.py's
--verify) and, with --replay-dir, saves each frame's linear output and
effective alpha (sum_t w_t alpha_t) for test_temporal.py --replay, which
scores them on its full processed-RGB metrics.

Example:
    venv_hailo/bin/python hailo_eval.py --har hailo/X_quantized.har \\
        --replay-dir /tmp/replay/X
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")  # exact float emulation (see hailo_convert)

import numpy as np
import torch

import synthetic_noise
from dataset_temporal import frame_paths
from denoisenet_temporal import to_net
from dng import DNG
from hailo_convert import _SENSOR_NAME, _pack, layout_axis, load_model

TEST_CLIPS = ["cabinet_D65_100_local_0", "cabinet_D50_36_static_0"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--torch", type=Path, metavar="PTH")
    src.add_argument("--har", type=Path)
    src.add_argument("--tflite", type=Path)
    src.add_argument("--device", type=Path, metavar="HEF")
    p.add_argument("--pi", default="pi@davidp-hailo", help="ssh target for --device")
    p.add_argument("--compare-har", type=Path, default=None,
                   help="with --device: the quantised .har to check the device against")
    p.add_argument("--clips", nargs="+", default=TEST_CLIPS)
    p.add_argument("--dataset", default="/opt/datasets/IMX662_temporal", metavar="ROOT")
    p.add_argument("--gain", type=float, default=64.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frames", type=int, default=None, help="default: all")
    p.add_argument("--tile-height", type=int, default=80)
    p.add_argument("--tile-width", type=int, default=484)
    p.add_argument("--min-overlap", type=int, default=4)
    p.add_argument("--whole-frame", action="store_true",
                   help="run the whole frame through the core at once (--torch only)")
    p.add_argument("--replay-dir", type=Path, default=None,
                   help="save <dir>/<clip>/<frame>.npz for test_temporal.py --replay")
    p.add_argument("--summary-json", type=Path, default=None)
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Cores: (xs, ps) NCHW float32 numpy, (T, 16, h, w), in sqrt space
#        -> (r (T, 16, h, w), a (T, 1, h, w))

class TorchCore:
    def __init__(self, pth: Path) -> None:
        self.model, _ = load_model(pth)
        self.name = f"torch {pth}"

    def __call__(self, xs, ps):
        with torch.no_grad():
            r, a = self.model.core(torch.from_numpy(xs), torch.from_numpy(ps))
        return r.numpy(), a.numpy()


class HailoCore:
    """A .har in the emulator. Keeps one inference context open for all
    frames."""

    def __init__(self, har: Path) -> None:
        from hailo_sdk_client import ClientRunner, InferenceContext
        self.runner = ClientRunner(har=str(har))
        state = str(self.runner.state).lower()
        self.quantized = "quantized" in state or "compiled" in state
        ctx = InferenceContext.SDK_QUANTIZED if self.quantized else InferenceContext.SDK_NATIVE
        self.name = f"hailo {'SDK_QUANTIZED' if self.quantized else 'SDK_NATIVE'} {har}"
        hn = self.runner.get_hn_dict()
        self.inputs = {}
        for lname, layer in hn["layers"].items():
            if layer["type"] == "input_layer":
                for o in ("x", "prev"):
                    if o in layer.get("original_names", []):
                        self.inputs[o] = lname
        assert set(self.inputs) == {"x", "prev"}, self.inputs
        self._cm = self.runner.infer_context(ctx)
        self.ctx = self._cm.__enter__()

    def __call__(self, xs, ps):
        def feed(v):
            v = v.transpose(0, 2, 3, 1)
            return np.round(v * 255.0) if self.quantized else v
        res = self.runner.infer(self.ctx, {self.inputs["x"]: feed(xs),
                                           self.inputs["prev"]: feed(ps)})
        res = res if isinstance(res, (list, tuple)) else [res]
        r = next(o for o in res if o.shape[-1] == 16)
        a = next(o for o in res if o.shape[-1] == 1)
        return (r.transpose(0, 3, 1, 2).astype(np.float32),
                a.transpose(0, 3, 1, 2).astype(np.float32))


class DeviceCore:
    """A .hef on the Hailo, via hailo_device.py over ssh. The input layer names
    come from the .har it was compiled from (its quantised .har)."""

    def __init__(self, hef: Path, pi: str, har: Path, compare: bool) -> None:
        import subprocess
        self.emulator = HailoCore(har)
        names = self.emulator.inputs
        remote = f"/tmp/hailo_eval_{os.getpid()}"
        subprocess.run(["ssh", pi, f"mkdir -p {remote}"], check=True)
        subprocess.run(["scp", "-q", str(hef), str(Path(__file__).with_name("hailo_device.py")),
                        f"{pi}:{remote}/"], check=True)
        self.proc = subprocess.Popen(
            ["ssh", pi, f"python3 {remote}/hailo_device.py {remote}/{hef.name} "
                        f"{names['x']} {names['prev']}; rm -rf {remote}"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        header = json.loads(self.proc.stdout.readline())
        self.in_shape = tuple(header["input_shape"])
        self.outs = header["outputs"]
        self.compare = compare
        self.diffs = {"r": 0.0, "a": 0.0}   # worst |device - emulator| in output steps
        self.name = f"device {hef} on {pi}"

    def _read(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                raise EOFError("hailo_device.py exited")
            buf += chunk
        return bytes(buf)

    def __call__(self, xs, ps):
        import struct
        q = lambda v: np.round(v.transpose(0, 2, 3, 1) * 255.0).astype(np.uint8)
        xq, pq = q(xs), q(ps)
        assert xq.shape[1:] == self.in_shape, (xq.shape, self.in_shape)
        n = xq.shape[0]
        self.proc.stdin.write(struct.pack("<I", n) + xq.tobytes() + pq.tobytes())
        self.proc.stdin.flush()
        res = {}
        for o in self.outs:
            shape = (n, *o["shape"])
            raw = np.frombuffer(self._read(int(np.prod(shape)) * 2), np.uint16).reshape(shape)
            key = "r" if shape[-1] == 16 else "a"
            res[key] = ((raw.astype(np.float32) - o["zp"]) * o["scale"]).transpose(0, 3, 1, 2)
            res[key + "_scale"] = o["scale"]
        if self.compare:
            er, ea = self.emulator(xs, ps)
            self.diffs["r"] = max(self.diffs["r"], float(np.abs(er - res["r"]).max() / res["r_scale"]))
            self.diffs["a"] = max(self.diffs["a"], float(np.abs(ea - res["a"]).max() / res["a_scale"]))
        return res["r"], res["a"]

    def close(self) -> None:
        import struct
        self.proc.stdin.write(struct.pack("<I", 0))
        self.proc.stdin.close()
        self.proc.wait()


class TfliteCore:
    """A convert_temporal.py export: inputs x then prev, NHWC; int8 or fp32."""

    def __init__(self, path: Path) -> None:
        import tensorflow as tf
        self.interp = tf.lite.Interpreter(model_path=str(path), num_threads=8)
        self.interp.allocate_tensors()
        self.ins = self.interp.get_input_details()
        self.outs = self.interp.get_output_details()
        self.shape = tuple(self.ins[0]["shape"][1:3])
        self.name = f"tflite {path}"

    def _q(self, v, d):
        if d["dtype"] == np.float32:
            return v.astype(np.float32)
        s, z = d["quantization"]
        return np.clip(np.round(v / s) + z, -128, 127).astype(d["dtype"])

    def _dq(self, v, d):
        if d["dtype"] == np.float32:
            return v
        s, z = d["quantization"]
        return (v.astype(np.float32) - z) * s

    def __call__(self, xs, ps):
        rs, as_ = [], []
        for x, p in zip(xs, ps):
            for d, v in zip(self.ins, (x, p)):
                self.interp.set_tensor(d["index"], self._q(v.transpose(1, 2, 0)[None], d))
            self.interp.invoke()
            outs = [self._dq(self.interp.get_tensor(d["index"]), d) for d in self.outs]
            rs.append(next(o for o in outs if o.shape[-1] == 16)[0].transpose(2, 0, 1))
            as_.append(next(o for o in outs if o.shape[-1] == 1)[0].transpose(2, 0, 1))
        return np.stack(rs), np.stack(as_)


# ---------------------------------------------------------------------------

def clip_frames(clip_dir: Path, gain: float, seed: int, frames: int | None):
    """Yield (num, x, gt) as test_temporal.py makes them: x the packed,
    normalised noisy frame (rounded to uint16 first), gt the packed clean
    frame on the target gain's black level."""
    paths = frame_paths(clip_dir)
    if frames is not None:
        paths = paths[:frames]
    rng = np.random.default_rng(seed)
    defects = None
    target_black = synthetic_noise.black_level(gain)
    for dp in paths:
        d = DNG(str(dp), sensor_name=_SENSOR_NAME)
        bayer = d.bayer
        if defects is None:
            defects = synthetic_noise.make_defect_map(shape=bayer.shape, seed=seed)
        pixel = bayer.astype(np.float32) - d.black_level + target_black
        noisy = synthetic_noise.add_noise(pixel, gain, rng, defects).astype(np.uint16)
        gt = np.clip(pixel, 0, d.white_level)
        yield dp.stem, _pack(noisy, d.white_level).numpy(), _pack(gt, d.white_level).numpy()


class TiledHost:
    """The host's per-frame work: tile, run the core, complete and cross-fade
    in float, keep prev (sqrt space)."""

    def __init__(self, core, h: int, w: int, tile_h: int | None, tile_w: int | None,
                 min_overlap: int) -> None:
        self.core = core
        th, tw = (h, w) if tile_h is None else (tile_h, tile_w)
        self.ys, self.wy = layout_axis(h, th, min_overlap)
        self.xs, self.wx = layout_axis(w, tw, min_overlap)
        self.th, self.tw = min(th, h), min(tw, w)
        self.prev = None

    def step(self, x_lin: np.ndarray):
        """x_lin (1, 16, H, W) linear -> (out linear, alpha_eff) both (1, C, H, W)."""
        xs = to_net(torch.from_numpy(x_lin)).numpy()
        first = self.prev is None
        ps = np.zeros_like(xs) if first else self.prev
        tiles = [(i, j) for i in range(len(self.ys)) for j in range(len(self.xs))]
        th, tw = self.th, self.tw
        xt = np.concatenate([xs[:, :, self.ys[i]:self.ys[i] + th, self.xs[j]:self.xs[j] + tw]
                             for i, j in tiles])
        pt = np.concatenate([ps[:, :, self.ys[i]:self.ys[i] + th, self.xs[j]:self.xs[j] + tw]
                             for i, j in tiles])
        r, a = self.core(xt, pt)
        acc = np.zeros_like(xs)
        alpha_eff = np.zeros_like(xs[:, :1])
        for k, (i, j) in enumerate(tiles):
            ysl = slice(self.ys[i], self.ys[i] + th)
            xsl = slice(self.xs[j], self.xs[j] + tw)
            wgt = (self.wy[i, ysl][:, None] * self.wx[j, xsl][None, :])[None, None]
            s = np.clip(xt[k:k + 1] + r[k:k + 1], 0.0, 1.0)
            if first:
                acc[:, :, ysl, xsl] += wgt * s
            else:
                alpha = 1.0 / (1.0 + np.exp(-a[k:k + 1]))
                acc[:, :, ysl, xsl] += wgt * alpha * (s - pt[k:k + 1])
                alpha_eff[:, :, ysl, xsl] += wgt * alpha
        out = acc if first else ps + acc
        self.prev = out.astype(np.float32)
        return self.prev * self.prev, (None if first else alpha_eff)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    return float(10 * np.log10(1.0 / max(np.mean((a - b) ** 2), 1e-12)))


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.torch:
        core = TorchCore(args.torch)
    elif args.har:
        core = HailoCore(args.har)
    elif args.device:
        if args.compare_har is None:
            sys.exit("error: --device needs --compare-har (the quantised .har, for its input names)")
        core = DeviceCore(args.device, args.pi, args.compare_har, compare=True)
    else:
        core = TfliteCore(args.tflite)
    whole = args.whole_frame or args.tflite is not None
    print(f"core: {core.name}  ({'whole frame' if whole else f'{args.tile_height}x{args.tile_width} tiles'})")
    summary = {"core": core.name, "whole_frame": whole, "gain": args.gain, "clips": {}}
    for clip in args.clips:
        host = None
        vals = []
        rdir = args.replay_dir / clip if args.replay_dir else None
        if rdir:
            rdir.mkdir(parents=True, exist_ok=True)
        for num, x, gt in clip_frames(Path(args.dataset) / clip, args.gain, args.seed,
                                      args.frames):
            if host is None:
                h, w = x.shape[2:]
                if args.tflite is not None and tuple(core.shape) != (h, w):
                    sys.exit(f"error: the .tflite is {core.shape}, the frame {(h, w)}")
                host = TiledHost(core, h, w, None if whole else args.tile_height,
                                 None if whole else args.tile_width, args.min_overlap)
            out, alpha = host.step(x)
            vals.append(psnr(out, gt))
            if rdir:
                np.savez(rdir / f"{num}.npz", pred=out,
                         alpha=alpha if alpha is not None else np.zeros(0),
                         x_sum=x.astype(np.float64).sum())
        print(f"  {clip}: {len(vals)} frames, linear PSNR mean {np.mean(vals):.3f} dB "
              f"(frame 0 {vals[0]:.3f}, last {vals[-1]:.3f})")
        summary["clips"][clip] = {"psnr_linear": float(np.mean(vals)),
                                  "psnr_linear_frames": vals}
        if isinstance(core, DeviceCore):
            print(f"  device vs emulator, worst |diff| so far in output steps: "
                  f"residual {core.diffs['r']:.2f}, alpha {core.diffs['a']:.2f}")
            summary["device_vs_emulator_steps"] = dict(core.diffs)
    if isinstance(core, DeviceCore):
        core.close()
    if args.summary_json:
        args.summary_json.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
