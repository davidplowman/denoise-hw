"""Global motion estimation and shifting of the recurrent state, as the host
does it (denoise_bstm.cpp: addProfiles, matchProfiles, buildShiftMap and
shiftedPrev), in torch and batched, for training, testing and verification.

Everything works on the network's packed layout, (B, 16, H/4, W/4), where
channel c*4 + i*2 + j is Bayer plane c at plane position (2y + i, 2x + j)
(see space_to_depth). Shifts and motion ranges are in plane pixels -- one
2x2 Bayer quad, 2 raw pixels -- so that the Bayer phase is kept and a shift
is an exact copy. A motion (dy, dx) means content at plane position (P, Q)
of the previous result is at (P + dy, Q + dx) in the current frame, and the
shifted state reads prev[clamp(P - dy)][clamp(Q - dx)], clamped to the frame.

The estimate matches each axis's 1D profile of the current frame, x, with
that of the previous result, prev, both in the network's (sqrt) space:

  - each quad's "luminance" is the sum of its 4 Bayer values;
  - the row profile sums each plane row over all but range_x plane pixels at
    either side, the column profile each plane column over all but range_y
    at top and bottom (the edges across which motion along the other axis
    moves content in and out of the frame);
  - profiles are compared as gradients, by their sum of absolute
    differences over the same positions for every shift m in [-M, M];
  - the best m (ties to the smaller |m|, then to the negative one, as the
    host's search runs upwards from -M) is used unless it's rejected: no
    detail (median cost 0), at the search limit (|m| = M), or a confidence,
    (median - best) / median, below the threshold. Rejected, the shift is 0.

For an int8 model, the host builds the current frame's profiles from the
quantised x (round(255 * x), times its scale 1/255), and the previous
result's from the float state; quantise_cur reproduces that. The host also
indexes its square-root table by raw >> 4 (12-bit data); that isn't modelled.
The algorithm is the host's, but sums are accumulated in a different order,
so the floating-point costs (and so near-exact ties) can differ in the last
bits.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from denoisenet_temporal import depth_to_space, shift_packed  # noqa: F401 (re-exported)

# MotionEstimate.reason codes, as the host's MotionMatch::rejected
OK, NO_DETAIL, AT_LIMIT, LOW_CONFIDENCE = 0, 1, 2, 3
REASONS = {OK: "ok", NO_DETAIL: "no detail", AT_LIMIT: "at the search limit",
           LOW_CONFIDENCE: "low confidence"}


@dataclass
class MotionConfig:
    """The host's motion_range_x, motion_range_y (raw pixels, even; 0 turns
    that axis off) and motion_threshold."""
    range_x: int = 0
    range_y: int = 0
    threshold: float = 0.1
    quantise_cur: bool = True

    def __post_init__(self) -> None:
        for r in (self.range_x, self.range_y):
            if r < 0 or r % 2:
                raise ValueError("motion ranges must be even and not negative")
        if self.threshold < 0:
            raise ValueError("motion threshold must not be negative")

    @property
    def enabled(self) -> bool:
        return bool(self.range_x or self.range_y)

    def plane_ranges(self, plane_h: int, plane_w: int) -> tuple[int, int]:
        """(my, mx) in plane pixels for a frame of plane_h x plane_w plane
        pixels. As the host, an axis whose search would leave less than half
        the frame to compare is left uncompensated (0)."""
        my, mx = self.range_y // 2, self.range_x // 2
        return (0 if 4 * my > plane_h else my), (0 if 4 * mx > plane_w else mx)


@dataclass
class MotionEstimate:
    """Per batch element: shift (B, 2) long, (dy, dx) in plane pixels, the
    shift to use (0 where rejected), and per axis (dy then dx), best (B, 2)
    long, the best match whether used or not, confidence (B, 2) and reason
    (B, 2) long (see REASONS). An axis that's off has all of them 0."""
    shift: torch.Tensor
    best: torch.Tensor
    confidence: torch.Tensor
    reason: torch.Tensor


def quad_luminance(packed: torch.Tensor) -> torch.Tensor:
    """(B, 16, h, w) packed -> (B, 2h, 2w): each quad's 4 Bayer values summed."""
    return depth_to_space(packed, 2).sum(dim=1)


def profiles(lum: torch.Tensor, my: int, mx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The row and column profiles of a (B, Hp, Wp) quad luminance, as
    addProfiles builds them: row[P] sums lum[P][mx : Wp - mx], col[Q] sums
    lum[my : Hp - my][Q]. A profile whose axis is off (my or mx 0) is None."""
    hp, wp = lum.shape[-2:]
    row = lum[:, :, mx:wp - mx].sum(dim=2) if my else None
    col = lum[:, my:hp - my, :].sum(dim=1) if mx else None
    return row, col


def profile_costs(cur: torch.Tensor, prev: torch.Tensor, m0: int,
                  cur_scale: float = 1.0) -> torch.Tensor:
    """matchProfiles's costs: (B, 2*m0 + 1), for m = -m0 .. m0, of matching
    (B, N) profiles cur (scaled by cur_scale) and prev."""
    n = cur.shape[1] - 1
    g_cur = (cur[:, 1:] - cur[:, :-1]) * cur_scale
    g_prev = prev[:, 1:] - prev[:, :-1]

    dev = cur.device
    m = torch.arange(-m0, m0 + 1, device=dev)
    k = torch.arange(m0, n - m0, device=dev)              # k = m0 .. n-1-m0
    idx = k[None, :] - m[:, None]                         # (2m0+1, len), all in [0, n)
    return (g_cur[:, None, k] - g_prev[:, idx]).abs().sum(dim=2)


def match_profiles(cur: torch.Tensor, prev: torch.Tensor, m0: int, threshold: float,
                   cur_scale: float = 1.0):
    """matchProfiles, batched: cur and prev (B, N) profiles, cur scaled by
    cur_scale. Returns (shift, best, confidence, reason), each (B,)."""
    cost = profile_costs(cur, prev, m0, cur_scale)        # (B, 2m0+1)
    m = torch.arange(-m0, m0 + 1, device=cur.device)

    # the minimum cost, ties to the smaller |m| and then to the negative m
    best_cost = cost.min(dim=1, keepdim=True).values
    rank = 2 * m.abs() + (m > 0).long()
    rank = torch.where(cost == best_cost, rank[None, :], torch.iinfo(torch.long).max)
    best = m[rank.argmin(dim=1)]
    best_cost = best_cost[:, 0]

    median = cost.median(dim=1).values                   # 2m0+1 costs: the true median
    has_detail = median > 0
    confidence = torch.where(has_detail, (median - best_cost) / median.clamp(min=1e-30),
                             torch.zeros_like(median))

    reason = torch.full_like(best, OK)
    reason = torch.where(confidence < threshold, torch.full_like(best, LOW_CONFIDENCE), reason)
    reason = torch.where(best.abs() == m0, torch.full_like(best, AT_LIMIT), reason)
    reason = torch.where(~has_detail, torch.full_like(best, NO_DETAIL), reason)
    shift = torch.where(reason == OK, best, torch.zeros_like(best))
    return shift, best, confidence, reason


@torch.no_grad()
def estimate_motion(x_net: torch.Tensor, prev_net: torch.Tensor, cfg: MotionConfig) -> MotionEstimate:
    """The motion from the previous result to the current frame, as the host
    estimates it. x_net and prev_net are (B, 16, h, w), packed and in the
    network's (sqrt) space: the current frame (float, quantised here if
    cfg.quantise_cur) and the previous frame's result."""
    b, _, h, w = x_net.shape
    my, mx = cfg.plane_ranges(2 * h, 2 * w)
    x = x_net.float()
    if cfg.quantise_cur:
        x = torch.round(x * 255.0).clamp(0.0, 255.0)
    cur_scale = 1.0 / 255.0 if cfg.quantise_cur else 1.0
    row_cur, col_cur = profiles(quad_luminance(x), my, mx)
    row_prev, col_prev = profiles(quad_luminance(prev_net.float()), my, mx)

    zeros_l = torch.zeros(b, dtype=torch.long, device=x.device)
    zeros_f = torch.zeros(b, device=x.device)
    axes = []
    for m0, cur, prev in ((my, row_cur, row_prev), (mx, col_cur, col_prev)):
        if m0:
            axes.append(match_profiles(cur, prev, m0, cfg.threshold, cur_scale))
        else:
            axes.append((zeros_l, zeros_l, zeros_f, zeros_l))
    shift, best, confidence, reason = (torch.stack([ay, ax], dim=1) for ay, ax in zip(*axes))
    return MotionEstimate(shift, best, confidence, reason)
