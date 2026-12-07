"""Clean-room reimplementation of Stage 01: AULoudnessNormalizer (Norm / ldnm).

Clean-room provenance (see probes/probe10_norm.py and probes/probe_norm_close.py):
  - Audio path (0 ULP verified):
      * Exact 144-sample stereo lookahead delay (3.000 ms @ 48 kHz).
      * Pure broadband L/R-linked scalar gain g[i] multiplying x[i - 144].
      * Volume-invariant (0 ULP across mvsc = 0.25, 0.5, 0.75, 1.0).
      * Per-sample gain smoother: 200.0 Hz 1st-order bilinear Butterworth LPF
        in Apple's 3-tier vectorized TDF-II biquad (0 ULP across bs=1,4,8,16,64,512
        and on gain step transitions).
      * Block-size dependence: render calls slice at max 512 samples; the sidechain
        processes all n samples of each chunk, evaluates ONE target gain via
        Accelerate vvexpf(f(L_eff) * f32(ln(10)/20)) at the end of the chunk
        (reset g_init uses scalar expf), and smooths constant u through the
        200 Hz 3-tier TDF-II biquad.
  - Static gain curve f(L) (0 ULP verified across knots and 0.5 u_dB static scans):
      * Uniform cubic B-spline on fixed float32 grid L_k = -100.0f + k * 5.5f
        with left-to-right FMA Horner evaluation (FP_CONTRACT ON), sampled from
        the piecewise-linear curve with upward slope -M/(M+U) = -8/17, downward
        slope -(|T|-D)/|T| = -1/6, and ceiling +M = +8.0 dB.
  - Sidechain weighting & shared 30.0 ms power LPF (ALL 3 branches share p_fast):
      * ITU-R BS.1770-4 Stage 1 high-shelf -> Stage 2 (80 Hz 2nd-order Butterworth
        HPF when enable_sc_hp=1, replacing BS.1770 RLB HPF), realized via native
        Accelerate vDSP_biquadm (2 sections x 2 channels, f32-quantized coeffs);
        stereo power sum p[n] = w_L[n]^2 + w_R[n]^2 (floored at 1e-12f) ->
        shared 30.0 ms 1-pole LPF via native Accelerate vDSP_biquadm (1 section
        x 1 channel, pre-charged at reset to 1.0e-7f = -70.0 dB).
      * L_eff = max(L_det1, L_det2, L_det3):
          - Det 1 (0 ULP verified across bs=64, 128, 256, 512): max(p_fast) over
            sample_idx % 64 == 0 per render chunk -> vDSP_vdbcon -> -8.0f attack /
            -1.0f release; adaptive release tau = 0.064f * u where dimensionless
            multiplier u relaxes 1000.0f -> 1.0f via FMA u = fmaf(ad, 1 - u, u)
            with ad = n / f32(0.64 * sr) while L_f8 > -70.0f, and release
            L1 += (1.0f - expf(-dt_c / (0.064f * u))) * (L_f1 - L1).
          - Det 2 (0 ULP verified): 512-samp hop, 95-block sliding median on
            p_fast initialized to 10^(L_init/10) -> vDSP_vdbcon -> -5.0f attack /
            0.0f release with exact float32 pole a_b2 = 0x3f7ed2dc (FMA update).
          - Det 3 (4096-samp hop at sample_idx % 4096 == 0, push k>=4, out k>=5):
            0.8000 s (600 x 64-samp hops, pf64_ring initialized to 1.0e-7) boxcar
            of p_fast -> 3-slot 4096-samp FIFO (pm_fifo[3]) -> ITU-R BS.1770
            (-0.691 dB) 1001-bin 0.1 dB float32 leaky histogram [-100.0, 0.0] LKFS
            (bin index 1000 + llround(L * 10.01); 11-bin boxcar prior = 1.0f),
            bin_p[1001] via 16-byte-aligned vDSP_vramp(-100.0f, 0.1f, 1001) +
            vDSP_vsmsa + scalar expf, gated sum via vDSP_sve/vDSP_dotpr -> non-FMA
            L_I = 10.0f * log10f(pg / wg) - 0.691f, gated 1.000 s p_gate (-20 dB
            relative gate), ungated adaptive forgetting db = 10.0f * log10f(Rf),
            tau = fmaf(-0x3df5c235, db * db, 5.0f) for Rf in (1, sqrt(10)) ->
            expf((float)(-dt4k / (double)tau)) via vDSP_vsmul, rise-unlock guard
            (vDSP_vdbcon for L_fast_prev), and per-chunk -1.500 dB quiet-onset
            detector.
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
