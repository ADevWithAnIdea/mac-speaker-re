"""Clean-room native macOS reimplementation of 05_Tone2 (AUToneMeister / tmst, 2ch).

Clean-room provenance (see probes/probe09_tone12.py, probes/probe_tone_final.py):
  - Shares the native Accelerate/vDSP AUToneMeister C engine (`stages/stage08_tone3.c`
    / `stages/libstage08.dylib`) and `_BaseTmst2Ch` wrapper (`stages/stage03_tone1.py`).
  - Strongly `mvsc`-dependent loudness contour driven by 6 active `Aux` set-point
    records (`params 516–575`, targeting Slots `8, 1, 11, 5, 14, 15`):
      * Float32 piecewise-linear gain (dB) and piecewise-log frequency
        `f0 * expf(t * logf(f1 / f0))` across `A -> M -> B` (clamped outside `[A, B]`).
  - Exact two-stage cascade order + post-slot full-block startup crossfade:
      1. ALL 11 active static slots (`type = 0, 1, 3, 4`) run FIRST in strict slot
         order inside one native 2-channel `vDSP_biquadm` cascade.
      2. ALL 6 active dynamic slots (`Slots 0, 2, 3, 8, 10, 13`) run AFTER static
         slots in strict slot order (all 6 slots verified `0 ULP` in isolation):
           * Per-dynamic-slot AR triplets (`params 616 + 3*k`, `k = 0..5`):
             ONLY dynamic ordinal `k = 2` (Slot 3 @ 120.13 Hz) has `enable_ar = 1`
             (`attack = 20 ms, release = 100 ms`); the other 5 dynamic slots run with
             `enable_ar = 0`.
           * 5 downward dynamic peaking bands (`type = 15`: Slots `0, 2, 3, 10, 13`):
             `vDSP_vadd` mono sidechain -> `BP` (`SetCoefficientsSingle`) -> either
             Hilbert quadrature allpass (`ap2_coeffs_sinh` with float32 `(double)0.37f`,
             16-sample hop, `0.5f * sqrtf(fmaf(hb, hb, ha * ha))` matching `0.5f * vDSP_vdist`
             0/1,000,000, `vDSP_vdbcon(flag=1)`) when `enable_ar = 0` or `vDSP_svesq`
             RMS + FMA AR + `vDSP_vdbcon(flag=1)` when `enable_ar = 1` -> float32 44-knot
             Cubic B-Spline (`Af..Df`, FMA Horner) -> 3-tier float32 `20 Hz` `DynBq3` ->
             non-FMA mix `x + (G - 1.0f) * BP(x)`.
           * 1 upward dynamic low-shelf boost (`type = 17`: Slot 8):
             `vDSP_vadd` -> `LP2(f0)` (`SetCoefficientsSingle`) -> Hilbert centered at
             `sqrt(20 * f0)` (`0.37f`, `0.5f * sqrtf(fmaf(hb, hb, ha * ha))`,
             `vDSP_vdbcon(flag=1)`) -> float32 44-knot Cubic B-Spline (`is_up = 1`) ->
             `DynBq3` -> per-block `vDSP_meanv` pole target `fp = f0 * (1.0f / mean(G))`,
             `kp = tan(2*pi*fp/fs)` -> parallel float32 TDF-II LP1 with 32-sample chunked
             961-sample quadratic crossfade (`vDSP_vramp`/`vDSP_vsq`/`vDSP_vmul`/`vDSP_vadd`).
      3. Post-slot 1921-sample (`0..1920`) 32-sample chunked quadratic startup crossfade
         from full-block-aligned (`xf_run = ceil(1921/bs)*bs`) unmorphed base preset to
         `mvsc`-morphed bank.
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
