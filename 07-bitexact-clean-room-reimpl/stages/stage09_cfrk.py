"""Clean-room reimplementation of Stage 09: AUControlFreak (ControlFreakLF & ControlFreakHF).

Clean-room provenance (see probes/probe06_cfrk.py):
  - Order of operations (byte-exact): Input -> Output Saturation -> Lookahead True-Peak Limiter -> Output.
  - Output Saturation (Enable output saturation, param 16):
      * Block-rate adaptive detector: 7 kHz 4th-order Butterworth HPF + 13 kHz 2nd-order Butterworth LPF
        via native Accelerate vDSP_biquadm(3, 2) (3 sections x 2 channels, high-Q section first:
        [7k_Q_high, 7k_Q_low, 13k_LPF], Proakis/Mitra float32 FMA coefficients with 48 kHz s=1 b0 = 0x3eeda707) ->
        stereo RMS ratio via vDSP_svesq: d_blk = 20.0f * log10f(rms_bp / (rms_full + 1e-6f) + 1e-6f) ->
        float32 1-pole smoother r_blk = expf(-n / (0.1f * sr)), D = fmaf(1 - r_blk, d_blk - D, D), D_init = 0 dB ->
        s_db = clamp(0.5f*(D + 30.0f), -5.0f, 0.0f) dB -> blk_scale = min(1, 10^(MaxSat_dB/20) / block_peak) ->
        blk_db = 20.0f * log10f(blk_scale + 1e-6f) -> S = expf((s_db + blk_db) * (float)(ln10 / 20)), inv_S = 1.0f / S
        (0 / 5,227,800 BYTE-EXACT [0 ULP] across all 5 real tracks on LF sat_only & HF sat_only os=0 de=0/12!).
      * DeEsser (DeEsser strength > 0, param 19): native Accelerate vDSP_biquadm(1, 2) with 3-point
        magnitude-matched peaking EQ at w = 0, pi/3, 2*pi/3 (Q_p = Q, exact algebraic inverse 1/H_boost for
        pre-emphasis; literal 0 / 5,227,800 BYTE-EXACT [0 ULP] across all 5 real tracks on HF sat_only os=0 de=12!).
      * 2x Oversampling (Saturation oversampling mode == 1, param 1): 49-tap float32 2x polyphase FIR
        upsampler (fc = 18 kHz @ 96 kHz, gain 2.0, two 25-tap branches: even 2*h_caus[0,2,..,48] and
        odd 2*h_caus[1,3,..,47] padded with 0.0f at [24], convolved via Accelerate vDSP_conv(..., n, 25))
        -> Flavor 1 cubic waveshaper at 96 kHz -> 49-tap float32 2x FIR downsampler via Accelerate
        vDSP_dotpr(u_2x + 2*i, 1, h_rev, 1, &raw, 49), post-scaled by 24-sample zero-initialized delay
        on 1/S (literal 0 / 8,609,868 BYTE-EXACT [0 ULP, memcmp==0] across all 8 tracks on HF!).
      * Flavor 1 cubic waveshaper (0 ULP verified on [-3.5, +3.5]): pre-scale u = clamp(x * S, ±2.965f)
        (0x403dc28f) -> Accelerate vDSP_vpoly({-0x3e1d1a7f, 0, 0x3f818043, 0}) -> post-scale y = w * inv_S.
  - Lookahead True-Peak Limiter (Enable limiter, param 14):
      * Stereo-linked peak detector: raw max(|L|,|R|) for TruePeak=0 (0 ULP), or max(raw, 48-tap 4-phase
        symmetric Q13 [int / 8192.0f] 4x True-Peak polyphase FIR via vDSP_conv, 12 taps/phase, phases
        1/8, 3/8, 5/8, 7/8, each |tp_out[i]| scaled by +0.688 dB = 10^(0.688/20) = 0x3f8a8d15) for
        TruePeak=1 (literal 0 / 8,609,868 BYTE-EXACT [0 ULP, memcmp==0] across all 8 tracks on LF!).
      * Instantaneous gain: g_inst = min(1, T_eff / pk) with T_eff = 0x3f7fffd9 * 10^(Threshold_dB / 20).
      * Sliding-minimum hold of length (lookahead_samp + fast_rel_samp + 2 = 74 samples).
      * 24-tap half-sine FIR via Accelerate vDSP_conv with block-level idle bypass:
        runs gain computer + hold ring + FIR iff max(pk, |delayed|) > T_eff or lim_idle_blocks < 2;
        stay-awake counter resets to 1 only when min(g_sm) < 0.99f (otherwise increments to 2, freezing
        gain/hold state until the next wake-up block — exact Apple AUControlFreak behavior).
      * 24-sample stereo audio delay line multiplied by smoothed gain g_sm.
"""

from __future__ import annotations

import array
import ctypes
import subprocess
from pathlib import Path
from typing import Optional

import oracle

ROOT = Path(__file__).resolve().parent
C_SRC = ROOT / "stage09_cfrk.c"
DYLIB = ROOT / "libstage09.dylib"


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

_lib.cfrk_create.argtypes = [
    ctypes.c_double,  # sr
    ctypes.c_int,     # enable_limiter
    ctypes.c_int,     # enable_sat
    ctypes.c_int,     # os_mode
    ctypes.c_int,     # sat_flavor
    ctypes.c_int,     # true_peak
    ctypes.c_double,  # threshold_db
    ctypes.c_double,  # max_sat_db
    ctypes.c_double,  # lookahead_ms
    ctypes.c_double,  # fast_rel_ms
    ctypes.c_double,  # deesser_freq
    ctypes.c_double,  # deesser_strength
    ctypes.c_double,  # deesser_q
]
_lib.cfrk_create.restype = ctypes.c_void_p

_lib.cfrk_reset.argtypes = [ctypes.c_void_p]
_lib.cfrk_reset.restype = None

_lib.cfrk_destroy.argtypes = [ctypes.c_void_p]
_lib.cfrk_destroy.restype = None

_lib.cfrk_process_interleaved.argtypes = [
    ctypes.c_void_p,
    _c_f32_p,
    _c_f32_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
]
_lib.cfrk_process_interleaved.restype = None


class Stage09ControlFreak:
    """Clean-room AUControlFreak (cfrk) processor (ControlFreakLF or ControlFreakHF)."""

    def __init__(
        self,
        sample_rate: float = 48000.0,
        enable_limiter: int = 1,
        enable_sat: int = 1,
        os_mode: int = 0,
        sat_flavor: int = 1,
        true_peak: int = 1,
        threshold_db: float = -3.0,
        max_sat_db: float = 1.0,
        lookahead_ms: float = 0.5,
        fast_rel_ms: float = 1.0,
        deesser_freq: float = 10000.0,
        deesser_strength: float = 0.0,
        deesser_q: float = 1.0,
    ):
        self.sr = float(sample_rate)
        self._st = _lib.cfrk_create(
            self.sr,
            int(enable_limiter),
            int(enable_sat),
            int(os_mode),
            int(sat_flavor),
            int(true_peak),
            float(threshold_db),
            float(max_sat_db),
            float(lookahead_ms),
            float(fast_rel_ms),
            float(deesser_freq),
            float(deesser_strength),
            float(deesser_q),
        )
        if not self._st:
            raise MemoryError("cfrk_create failed")

    @classmethod
    def from_introspect(
        cls,
        box_name: str,
        plan_key: str = "AID37_general",
        sample_rate: float = 48000.0,
        **overrides,
    ) -> "Stage09ControlFreak":
        p = oracle.get_box_params_by_name(plan_key, box_name)
        kwargs = dict(
            sample_rate=sample_rate,
            enable_limiter=int(round(p["Enable limiter"])),
            enable_sat=int(round(p["Enable output saturation"])),
            os_mode=int(round(p["Saturation oversampling mode"])),
            sat_flavor=int(round(p["Saturation Flavor"])),
            true_peak=int(round(p["TruePeak"])),
            threshold_db=float(p["Threshold"]),
            max_sat_db=float(p["Max saturation"]),
            lookahead_ms=float(p["Lookahead"]),
            fast_rel_ms=float(p["FastGainReleaseTime"]),
            deesser_freq=float(p["DeEsser frequency"]),
            deesser_strength=float(p["DeEsser strength"]),
            deesser_q=float(p["DeEsser quality"]),
        )
        kwargs.update(overrides)
        return cls(**kwargs)

    def reset(self) -> None:
        if self._st:
            _lib.cfrk_reset(self._st)

    def __del__(self):
        if getattr(self, "_st", None):
            _lib.cfrk_destroy(self._st)
            self._st = None

    def process_interleaved(
        self,
        samples: array.array,
        n_ch: int = 2,
        block_size: int = 512,
    ) -> array.array:
        if n_ch != 2:
            raise ValueError(f"AUControlFreak expects 2 channels, got {n_ch}")
        buf_in = (
            samples
            if isinstance(samples, array.array) and samples.typecode == "f"
            else array.array("f", samples)
        )
        n_frames = len(buf_in) // 2
        buf_out = array.array("f", [0.0]) * (n_frames * 2)
        in_ptr = (ctypes.c_float * len(buf_in)).from_buffer(buf_in)
        out_ptr = (ctypes.c_float * len(buf_out)).from_buffer(buf_out)
        _lib.cfrk_process_interleaved(self._st, in_ptr, out_ptr, n_frames, block_size)
        return buf_out
