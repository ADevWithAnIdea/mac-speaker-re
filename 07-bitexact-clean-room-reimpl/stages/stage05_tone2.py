"""Clean-room native macOS reimplementation of 05_Tone2 (AUToneMeister / tmst, 2ch).

Clean-room provenance (see probes/probe09_tone12.py):
  - Shares the native Accelerate/vDSP AUToneMeister C engine (`stages/stage08_tone3.c`
    / `stages/libstage08.dylib`) and `_BaseTmst2Ch` wrapper (`stages/stage03_tone1.py`).
  - Strongly `mvsc`-dependent loudness contour driven by 6 active `Aux` set-point
    records (`params 516–575`, targeting Slots `8, 1, 11, 5, 14, 15`):
      * Piecewise-linear interpolation in gain (dB) and piecewise-log (geometric)
        interpolation in frequency (Hz) across `A -> M -> B` (clamped outside `[A, B]`).
  - Exact two-stage cascade order proven via black-box oracle ablation:
      1. ALL 11 active static slots (`type = 0, 1, 3, 4`) run FIRST in strict slot
         order inside one native 2-channel `vDSP_biquadm` cascade (`155.87 dB` match
         vs oracle).
      2. ALL 6 active dynamic slots (`Slots 0, 2, 3, 8, 10, 13`) run AFTER static
         slots in strict slot order (`177.41 dB` match vs oracle):
           * Per-dynamic-slot AR triplets (`params 616 + 3*k`, `k = 0..5`):
             ONLY dynamic ordinal `k = 2` (Slot 3 @ 120.13 Hz) has `enable_ar = 1`
             (`attack = 20 ms, release = 100 ms`); the other 5 dynamic slots run with
             `enable_ar = 0`.
           * 5 downward dynamic peaking bands (`type = 15`: Slots `0, 2, 3, 10, 13`),
             using a full-rate (`48 kHz`) 2+2 real-pole elliptic (1-decade `B = 10`) IIR
             allpass Hilbert quadrature envelope centered at `f0` with `16`-sample ZOH
             gain-computer hop when `enable_ar = 0` or block-RMS + `exp(-dt/tau)` AR when
             `enable_ar = 1`, mapped through AUToneMeister's exact 44-knot `[-100, 0] dB`
             (`step = 100/43 dB`) Uniform Cubic B-Spline gain-transfer LUT and smoothed by
             Apple's 3-tier float32 `20 Hz` 2nd-order LPF (`DynBq3`).
           * 1 upward dynamic low-shelf boost (`type = 17`: Slot 8, `Aux`-morphed
             `g = 18 -> 8 -> 3.5 dB`, `f0 = 400 -> 374.17 -> 360 Hz`, `R = 2.5:1`,
             `T = -14.6952 dB`): boost below `T` given by `clamp((1-1/R)*(T-L), 0, g_max)`
             through the same 44-knot `[-100, 0] dB` Cubic B-Spline LUT, 2nd-order
             Butterworth `LP2(f0)` mono `L + R` sidechain + full-rate (`48 kHz`) 2+2
             elliptic Hilbert centered at `f0 / sqrt(20)` (`hop = 16`), 3-tier float32
             `20 Hz` linear-`G` smoother, and parallel TDF-II 1st-order LP1
             `y = x + (G - 1) * LP1(K_p)(x)` (`114.2 dB` exact on static impulse) with
             `K = 2*pi*f0/fs`, `1024`-sample boxcar-averaged pole target `K_p = K / mean(G)`,
             and a `961`-sample (`20 ms + 1`) quadratic output crossfade `w(t) = (t/960)^2`.
"""

from __future__ import annotations

import array
import sys
from pathlib import Path
from typing import Dict, Optional

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stages.stage03_tone1 import _BaseTmst2Ch
from stages.stage08_tone3 import INTROSPECT_DEFAULT, REIMPL_DIR


class Stage05Tone2(_BaseTmst2Ch):
    """Clean-room 2-channel AUToneMeister (05_Tone2) processor with Aux/mvsc morphing."""

    BOX_NAME = "Tone2"


def run_tone2(
    in2: array.array,
    mvsc: float = 0.75,
    block_size: int = 512,
    overrides: Optional[Dict[int, float]] = None,
    introspect_path: Path | str = INTROSPECT_DEFAULT,
    sample_rate: float = 48000.0,
) -> array.array:
    """Convenience wrapper: process interleaved 2-channel float32 audio through Tone2."""
    stage = Stage05Tone2(
        mvsc=mvsc,
        introspect_path=introspect_path,
        overrides=overrides,
        sample_rate=sample_rate,
    )
    return stage.process_interleaved(in2, block_size=block_size)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(REIMPL_DIR))
    import oracle

    print("=== Stage05Tone2 verification on system_sounds across mvsc = 0.25, 0.5, 0.75, 1.0 ===")
    for vtag, v in [("v025", 0.25), ("v050", 0.50), ("v075", 0.75), ("v100", 1.00)]:
        cap = REIMPL_DIR.parent / "stage_analysis" / "captures" / f"system_sounds_{vtag}_Poff"
        in2 = oracle.read_f32(cap / "04_XTC.f32")
        ref = oracle.read_f32(cap / "05_Tone2.f32")
        pred = run_tone2(in2, mvsc=v, block_size=512)
        cmp = oracle.compare_f32(ref, pred)
        print(
            f"  {vtag} (mvsc={v:.2f}): SNR={cmp['snr_db']:6.2f} dB | "
            f"max_abs={cmp['max_abs']:.5f} | diffs={cmp['diffs']}/{cmp['n']}"
        )
