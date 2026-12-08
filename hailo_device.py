#!/usr/bin/env python3
"""Tile server for on-device checks: runs on the Pi (system python3 with
hailo_platform), driven over stdin/stdout by hailo_eval.py --device.

    python3 hailo_device.py MODEL.hef X_INPUT PREV_INPUT

On start it writes one JSON line describing the outputs (name, shape, uint16
quant scale / zero point). Then, repeatedly, it reads a little-endian uint32
tile count n (0 ends), then n x tiles and n prev tiles, each uint8 HWC
(the HEF's input shape), and writes back, for each output in the order
announced, its n raw uint16 HWC tiles. Tiles are queued back to back with
the async API, as the libcamera stage will run them.
"""

import json
import struct
import sys

import numpy as np
from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice


def read_exact(f, n: int) -> bytearray:
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return buf  # writeable, so numpy views of it are too (HailoRT needs that)


def main() -> None:
    hef, x_name, prev_name = sys.argv[1:4]
    fin, fout = sys.stdin.buffer, sys.stdout.buffer
    params = VDevice.create_params()
    # the async InferModel API needs the scheduler (Python's default is none)
    params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
    with VDevice(params) as vdevice:
        model = vdevice.create_infer_model(hef)
        for name in model.input_names:
            model.input(name).set_format_type(FormatType.UINT8)
        for name in model.output_names:
            model.output(name).set_format_type(FormatType.UINT16)
        in_shape = tuple(model.input(x_name).shape)
        outs = [(n, tuple(model.output(n).shape), model.output(n).quant_infos[0])
                for n in model.output_names]
        header = {"input_shape": in_shape,
                  "outputs": [{"name": n, "shape": s, "scale": q.qp_scale, "zp": q.qp_zp}
                              for n, s, q in outs]}
        fout.write((json.dumps(header) + "\n").encode())
        fout.flush()
        tile_bytes = int(np.prod(in_shape))
        with model.configure() as configured:
            while True:
                (n,) = struct.unpack("<I", read_exact(fin, 4))
                if n == 0:
                    break
                xs = np.frombuffer(read_exact(fin, n * tile_bytes), np.uint8).reshape(n, *in_shape)
                ps = np.frombuffer(read_exact(fin, n * tile_bytes), np.uint8).reshape(n, *in_shape)
                results = [{name: np.empty(shape, np.uint16) for name, shape, _ in outs}
                           for _ in range(n)]
                job = None
                for k in range(n):
                    bindings = configured.create_bindings(output_buffers=results[k])
                    bindings.input(x_name).set_buffer(np.ascontiguousarray(xs[k]))
                    bindings.input(prev_name).set_buffer(np.ascontiguousarray(ps[k]))
                    configured.wait_for_async_ready(timeout_ms=10000)
                    job = configured.run_async([bindings])
                job.wait(10000)
                for name, _, _ in outs:
                    for k in range(n):
                        fout.write(results[k][name].tobytes())
                fout.flush()


if __name__ == "__main__":
    main()
