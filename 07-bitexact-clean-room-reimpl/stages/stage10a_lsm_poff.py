"""Clean-room bit-exact (0 ULP) reimplementation of 10a_LSM (Protection = off).

Clean-room provenance (see PROVENANCE.md & probes/probe03_lsm_poff.py):
  - Stereo (2 ch) input -> 4 ch output:
      * ch0, ch1 (woofers L/R): resonator compensation biquad (before delay) + 352-sample delay.
      * ch2, ch3 (tweeters L/R): bypass (UseCompensation=0) + 352-sample delay.
      * All 4 channels canonicalize -0.0 -> +0.0 (`y + 0.0f`).
  - Resonator compensation biquad coefficients derived in float64 via unwarped bilinear
    transform (s = 2*fs*(z-1)/(z+1)) from Thiele-Small parameters (Rdc, Bl, Mms, Rms, Kms)
    and target (DesiredResonatorFrequency, DesiredResonatorQuality, MaxDCBoost), then
    quantized to IEEE-754 float32:
      w0 = sqrt(Kms / Mms), f0 = w0 / (2*pi), Q0 = sqrt(Kms * Mms) / (Rms + Bl^2 / Rdc)
      fp = max(f_des, f0 * 10^(-MaxDCBoost / 40)), wp = 2*pi*fp, Qp = Q_des
      For AID37_general: b0=0x3f7d9dd7, b1=0xbff9c4c0, b2=0x3f7715b1,
                         a1=0xbff9ce5d, a2=0x3f74a04d (0 ULP on all 5 coefficients).
  - Biquad execution: 3-tier vectorized TDF-II (8-wide -> 4-wide -> scalar tail) using
    H[0..7], C1[0..7], C2[0..7] precomputed in float64 from the float32 coefficients and
    cast to float32:
      * 8-wide: lanes 0..3 sequential FMA (x0..xk, C1*z1, C2*z2);
                lanes 4..7 2-accumulator split A=(x0..x3, C1*z1), B=(x4, C2*z2, x5..xk), y=A+B;
                state update z1=fma(-a1,y7,fma(-a2,y6,fma(b1,x7,b2*x6))), z2=fma(-a2,y7,b2*x7).
      * 4-wide: same lo formula on lanes 0..3 and state update from (x2,x3,y2,y3).
      * Scalar: out=fma(b0,x,z1), z1=fma(-a1,out,fma(b1,x,z2)), z2=fma(b2,x,-a2*out).
"""

from __future__ import annotations

import array
import ctypes
import math
import subprocess
from pathlib import Path
from typing import Dict, Tuple

from mac_primitives import as_f32_ptr, f32

STAGES_DIR = Path(__file__).resolve().parent
C_SRC = STAGES_DIR / "stage10a_lsm_poff.c"
DYLIB = STAGES_DIR / "libstage10a.dylib"


def _ensure_built() -> Path:
    if not DYLIB.exists() or C_SRC.stat().st_mtime > DYLIB.stat().st_mtime:
        subprocess.run(
            ["clang", "-O2", "-fPIC", "-shared", str(C_SRC), "-lm", "-o", str(DYLIB)],
            check=True,
        )
    return DYLIB


_lib = ctypes.CDLL(str(_ensure_built()))
_c_f32_p = ctypes.POINTER(ctypes.c_float)

_lib.lsm_poff_create.argtypes = [
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
    ctypes.c_size_t,
]
_lib.lsm_poff_create.restype = ctypes.c_void_p

_lib.lsm_poff_reset.argtypes = [ctypes.c_void_p]
_lib.lsm_poff_reset.restype = None

_lib.lsm_poff_destroy.argtypes = [ctypes.c_void_p]
_lib.lsm_poff_destroy.restype = None

_lib.lsm_poff_process_interleaved.argtypes = [
    ctypes.c_void_p, _c_f32_p, _c_f32_p, ctypes.c_size_t, ctypes.c_size_t,
]
_lib.lsm_poff_process_interleaved.restype = None


def compute_resonator_biquad_f32(
    rdc_ohms: float,
    bl_tm: float,
    mms_grams: float,
    rms_kg_s: float,
    kms_n_m: float,
    f_des_hz: float,
    q_des: float,
    max_dc_boost_db: float,
    sample_rate: float = 48000.0,
) -> Tuple[float, float, float, float, float]:
    """Derive exact float32 TDF-II resonator compensation biquad coefficients."""
    mms = float(mms_grams) * 1e-3
    kms = float(kms_n_m)
    rms = float(rms_kg_s)
    bl = float(bl_tm)
    rdc = float(rdc_ohms)

    w0 = math.sqrt(kms / mms)
    f0 = w0 / (2.0 * math.pi)
    q0 = math.sqrt(kms * mms) / (rms + (bl * bl) / rdc)

    fp = max(float(f_des_hz), f0 * (10.0 ** (-float(max_dc_boost_db) / 40.0)))
    wp = 2.0 * math.pi * fp
    qp = float(q_des)

    K = 2.0 * float(sample_rate)
    K2 = K * K
    A0 = K2 + (wp / qp) * K + wp * wp

    b0 = f32((K2 + (w0 / q0) * K + w0 * w0) / A0)
    b1 = f32((2.0 * (w0 * w0 - K2)) / A0)
    b2 = f32((K2 - (w0 / q0) * K + w0 * w0) / A0)
    a1 = f32((2.0 * (wp * wp - K2)) / A0)
    a2 = f32((K2 - (wp / qp) * K + wp * wp) / A0)
    return b0, b1, b2, a1, a2


def _tuning_bank_base(tuning_idx: int) -> int:
    # LSM per-tuning parameter banks start at 15360 with stride 1024.
    return 15360 + int(tuning_idx) * 1024


class Stage10aLSMPoff:
    """Bit-exact clean-room model of 10a_LSM with Protection = off."""

    def __init__(
        self,
        coeffs_L: Tuple[float, float, float, float, float],
        coeffs_R: Tuple[float, float, float, float, float] | None = None,
        use_comp_L: bool = True,
        use_comp_R: bool = True,
        delay_samples: int = 352,
    ):
        if coeffs_R is None:
            coeffs_R = coeffs_L
        self.coeffs_L = tuple(f32(c) for c in coeffs_L)
        self.coeffs_R = tuple(f32(c) for c in coeffs_R)
        self.use_comp_L = bool(use_comp_L)
        self.use_comp_R = bool(use_comp_R)
        self.delay_samples = int(delay_samples)
        self._state = _lib.lsm_poff_create(
            *self.coeffs_L, int(self.use_comp_L),
            *self.coeffs_R, int(self.use_comp_R),
            self.delay_samples,
        )
        if not self._state:
            raise MemoryError("Failed to allocate LsmPoffState")

    @classmethod
    def from_lsm_params(
        cls,
        params_by_id: Dict[int, dict],
        sample_rate: float = 48000.0,
        delay_samples: int = 352,
    ) -> "Stage10aLSMPoff":
        def _val(pid: int) -> float:
            p = params_by_id[pid]
            return float(p.get("val", p.get("cur")))

        ch_coeffs = []
        ch_use = []
        for ch_pid in (2052, 2053):  # Ch0Tuning, Ch1Tuning
            base = _tuning_bank_base(int(round(_val(ch_pid))))
            use_comp = bool(int(round(_val(base + 24))))  # UseCompensation
            if use_comp:
                c = compute_resonator_biquad_f32(
                    rdc_ohms=_val(base + 1),
                    bl_tm=_val(base + 4),
                    mms_grams=_val(base + 5),
                    rms_kg_s=_val(base + 6),
                    kms_n_m=_val(base + 7),
                    f_des_hz=_val(base + 25),
                    q_des=_val(base + 26),
                    max_dc_boost_db=_val(base + 27),
                    sample_rate=sample_rate,
                )
            else:
                c = (1.0, 0.0, 0.0, 0.0, 0.0)
            ch_coeffs.append(c)
            ch_use.append(use_comp)

        return cls(
            coeffs_L=ch_coeffs[0],
            coeffs_R=ch_coeffs[1],
            use_comp_L=ch_use[0],
            use_comp_R=ch_use[1],
            delay_samples=delay_samples,
        )

    def reset(self) -> None:
        if self._state:
            _lib.lsm_poff_reset(self._state)

    def __del__(self) -> None:
        st = getattr(self, "_state", None)
        if st:
            _lib.lsm_poff_destroy(st)
            self._state = None

    def process_interleaved(
        self,
        samples_2ch: array.array,
        block_size: int = 512,
    ) -> array.array:
        """Process stereo interleaved float32 samples -> 4-channel interleaved float32."""
        if len(samples_2ch) % 2 != 0:
            raise ValueError(f"Expected stereo interleaved input, got len={len(samples_2ch)}")
        n_frames = len(samples_2ch) // 2
        out4 = array.array("f", [0.0]) * (n_frames * 4)
        if n_frames > 0:
            _lib.lsm_poff_process_interleaved(
                self._state,
                as_f32_ptr(samples_2ch),
                as_f32_ptr(out4),
                n_frames,
                int(block_size),
            )
        return out4
