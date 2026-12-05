"""Clean-room reimplementation of Stage 01: AULoudnessNormalizer (Norm / ldnm).

Clean-room provenance (see probes/probe10_norm.py):
  - Audio path (0 ULP verified):
      * Exact 144-sample stereo lookahead delay (3.000 ms @ 48 kHz).
      * Pure broadband L/R-linked scalar gain g[i] multiplying x[i - 144].
      * Volume-invariant (0 ULP across mvsc = 0.25, 0.5, 0.75, 1.0).
      * Per-sample gain smoother: 200.0 Hz 1st-order bilinear Butterworth LPF
        in Apple's 3-tier vectorized TDF-II biquad (0 ULP across bs=1,4,8,16,64,512
        and on gain step transitions).
      * Block-size dependence: render calls slice at max 512 samples; the sidechain
        processes all n samples of each chunk, evaluates ONE target gain
        u = expf((float)f(L_eff) * (float)(M_LN10 / 20.0)) at the end of the chunk,
        and smooths constant u through the 200 Hz 3-tier TDF-II biquad.
  - Static gain curve f(L) (9/13 knots 0 ULP, max 1 ULP across [-40, 0] dB):
      * Uniform cubic B-spline on knots L_k = T + 5.5*k sampled from the
        piecewise-linear curve with upward slope -M/(M+U) = -8/17, downward
        slope -(|T|-D)/|T| = -1/6, and ceiling +M = +8.0 dB.
  - Sidechain weighting & shared 30.0 ms power LPF (ALL 3 branches share p_fast):
      * ITU-R BS.1770-4 Stage 1 high-shelf -> Stage 2 (80 Hz 2nd-order Butterworth
        HPF when enable_sc_hp=1, replacing BS.1770 RLB HPF), realized via native
        Accelerate vDSP_biquadm (2 sections x 2 channels, f32-quantized coeffs);
        stereo power sum p[n] = w_L[n]^2 + w_R[n]^2 -> shared 30.0 ms 1-pole LPF
        via native Accelerate vDSP_biquadm (1 section x 1 channel, pre-charged at
        reset to exact -70.0 LKFS = 1.17246e-7).
      * L_eff = max(L_det1, L_det2, L_det3):
          - Det 1 (max(p_fast) over sample_idx % 64 == 0 per render chunk, evaluated
            once per chunk with dt_c): -8.0 dB attack / -1.0 dB release target
            (48.35 ms hysteresis), Forward-Euler adaptive release tau (64.0 s ->
            0.064 s, T_adapt = 0.64 s while L_f8 > -70 dB), and empirical
            chunk_idx == 1 sidechain biquadm reset.
          - Det 2 (512-samp hop): 95-block sliding median directly on p_fast,
            initialized to p_init_b2 = 10^(L_init/10) -> -5.0 dB attack / 0.0 dB
            release target with tau_b2 = 2.31601 s.
          - Det 3 (4096-samp hop at sample_idx % 4096 == 0, push k>=4, out k>=5):
            exact 0.8000 s (600 x 64-samp hops) boxcar directly on p_fast -> 3-slot
            4096-samp FIFO (pm_fifo[3]) -> ITU-R BS.1770 (-0.691 dB) 701-bin 0.1 dB
            leaky histogram [-70.0, 0.0] LKFS (bin index 700 + round(L * 10.01);
            delta prior W_init = 0.960/(4096/sr) = 11.25), absolute gate
            Lm > -70 LKFS, gated relative gate p_gate (init 0.0, 1.000 s LPF on
            delayed p_m updated only when Lm > -70 LKFS, -20.0 dB summation gate),
            ungated adaptive tau(R) skipping bin b_I (W_gt == 0 && W_lt > 0 ->
            tau = 2.0 s, else R = W_lt / W_gt ramping linearly on [1.29, 3.18]
            from 5.0 s -> 2.0 s), rise-unlock guard (512-sample max8 binary unlock
            + s-512 crossing clamp when L_d3_track == L_I_old), and per-chunk
            valley-to-onset -1.500 dB quiet-onset detector (slope < (n/512)^0.80)
            shifting L_d3_track, L_I, L_det3, hist_w (15 bins), and pm_fifo[0..2]
            by -1.500 dB (with transient sub-512 -1.500 dB L_eff dip cleared at
            %512 == 0).
"""

from __future__ import annotations

import array
import ctypes
import subprocess
from pathlib import Path

import oracle

ROOT = Path(__file__).resolve().parent
C_SRC = ROOT / "stage01_norm.c"
DYLIB = ROOT / "libstage01.dylib"


def _ensure_built() -> Path:
    if not DYLIB.exists() or C_SRC.stat().st_mtime > DYLIB.stat().st_mtime:
        subprocess.run(
            [
                "clang",
                "-O2",
                "-fPIC",
                "-shared",
                str(C_SRC),
                "-framework",
                "Accelerate",
                "-lm",
                "-o",
                str(DYLIB),
            ],
            check=True,
        )
    return DYLIB


_lib = ctypes.CDLL(str(_ensure_built()))
_c_f32_p = ctypes.POINTER(ctypes.c_float)

_lib.norm_create.argtypes = [
    ctypes.c_double,  # sr
    ctypes.c_int,     # enable
    ctypes.c_int,     # enable_comp
    ctypes.c_int,     # enable_sc_hp
    ctypes.c_double,  # sc_hp_freq
    ctypes.c_double,  # target_lkfs
    ctypes.c_double,  # max_gain_db
    ctypes.c_double,  # up_range_db
    ctypes.c_double,  # dn_range_db
    ctypes.c_double,  # exp_reset_lkfs
    ctypes.c_double,  # lookahead_ms
    ctypes.c_double,  # input_gain_db
    ctypes.c_double,  # output_gain_db
    ctypes.c_int,     # hold_adaptation
]
_lib.norm_create.restype = ctypes.c_void_p

_lib.norm_reset.argtypes = [ctypes.c_void_p]
_lib.norm_reset.restype = None

_lib.norm_destroy.argtypes = [ctypes.c_void_p]
_lib.norm_destroy.restype = None

_lib.norm_process_interleaved.argtypes = [
    ctypes.c_void_p,
    _c_f32_p,
    _c_f32_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
]
_lib.norm_process_interleaved.restype = None


class Stage01Norm:
    """Clean-room AULoudnessNormalizer (ldnm) processor."""

    def __init__(
        self,
        sample_rate: float = 48000.0,
        enable: int = 1,
        enable_comp: int = 1,
        enable_sc_hp: int = 1,
        sc_hp_freq: float = 80.0,
        target_lkfs: float = -12.0,
        max_gain_db: float = 8.0,
        up_range_db: float = 9.0,
        dn_range_db: float = 10.0,
        exp_reset_lkfs: float = -18.0,
        lookahead_ms: float = 3.0,
        input_gain_db: float = 0.0,
        output_gain_db: float = 0.0,
        hold_adaptation: int = 0,
    ):
        self.sr = float(sample_rate)
        self._st = _lib.norm_create(
            self.sr,
            int(enable),
            int(enable_comp),
            int(enable_sc_hp),
            float(sc_hp_freq),
            float(target_lkfs),
            float(max_gain_db),
            float(up_range_db),
            float(dn_range_db),
            float(exp_reset_lkfs),
            float(lookahead_ms),
            float(input_gain_db),
            float(output_gain_db),
            int(hold_adaptation),
        )
        if not self._st:
            raise MemoryError("norm_create failed")

    @classmethod
    def from_introspect(
        cls,
        box_name: str = "Norm",
        plan_key: str = "AID37_general",
        sample_rate: float = 48000.0,
        **overrides,
    ) -> "Stage01Norm":
        p = oracle.get_box_params_by_name(plan_key, box_name)
        kwargs = dict(
            sample_rate=sample_rate,
            enable=int(round(p["enable"])),
            enable_comp=int(round(p["enable compressor"])),
            enable_sc_hp=int(round(p["enable side-chain high pass"])),
            sc_hp_freq=float(p["side-chain high pass frequency"]),
            target_lkfs=float(p["target loudness"]),
            max_gain_db=float(p["max gain"]),
            up_range_db=float(p["upwards compression range"]),
            dn_range_db=float(p["downward compression range"]),
            exp_reset_lkfs=float(p["expected loudness after reset"]),
            lookahead_ms=float(p["lookahead delay"]),
            input_gain_db=float(p["input gain"]),
            output_gain_db=float(p["output gain"]),
            hold_adaptation=int(round(p["hold adaptation"])),
        )
        kwargs.update(overrides)
        return cls(**kwargs)

    def reset(self) -> None:
        if self._st:
            _lib.norm_reset(self._st)

    def __del__(self):
        if getattr(self, "_st", None):
            _lib.norm_destroy(self._st)
            self._st = None

    def process_interleaved(
        self,
        samples: array.array,
        n_ch: int = 2,
        block_size: int = 512,
    ) -> array.array:
        if n_ch != 2:
            raise ValueError(f"AULoudnessNormalizer expects 2 channels, got {n_ch}")
        buf_in = (
            samples
            if isinstance(samples, array.array) and samples.typecode == "f"
            else array.array("f", samples)
        )
        n_frames = len(buf_in) // 2
        buf_out = array.array("f", [0.0]) * (n_frames * 2)
        in_ptr = (ctypes.c_float * len(buf_in)).from_buffer(buf_in)
        out_ptr = (ctypes.c_float * len(buf_out)).from_buffer(buf_out)
        _lib.norm_process_interleaved(self._st, in_ptr, out_ptr, n_frames, block_size)
        return buf_out
