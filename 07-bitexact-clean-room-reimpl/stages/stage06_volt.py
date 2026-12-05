"""Clean-room bit-exact (0 ULP) reimplementation of 06_AUVolumeTaper (volt).

Clean-room provenance (see PROVENANCE.md & probes/probe01_volt.py, probe02_volt_bs.py):
  - CustomCurve_0..16 linear interpolation in dB -> f64 pow(10, db/20) -> f32 scalar gain.
  - PreGain dB -> expf(db * ln(10) / 20).
  - Steady-state (once |20*log10(y_last / g_target)| < 0.01 dB after ramp):
      y[i] = x[i] * g via vDSP_vsmul (0 ULP byte-exact).
  - Smoothing blocks (Block 0, and subsequent blocks while |20*log10(y_last / g_target)| >= 0.01 dB):
      1) Linear target ramp via native vDSP_vgen(g_prev, g_target, n) (or [g_prev] for n=1).
      2) 1-pole LPF (b0 = 1 - r, b1 = b2 = 0, a1 = -r, a2 = 0, where r = expf(-1 / (sr / 600)))
         executed using the exact same 3-tier vectorized TDF-II biquad as 10a_LSM:
           * H[k] = f32(f64(b) * f64(r)^k), C1[k] = f32(f64(r)^k) for k = 0..7.
           * 8-wide: lanes 0..3 sequential FMA (x0..xk, C1*z1);
                     lanes 4..7 2-accumulator split A=(x0..x3, C1*z1), B=(x4..xk), y=A+B;
                     z1 = r * y[7].
           * 4-wide: lanes 0..3 sequential FMA (x0..xk, C1*z1); z1 = r * y[3].
           * Scalar tail: out = fmaf(b, x, z1); z1 = r * out.
      Achieves 0 ULP byte-exact across ALL block sizes (1, 2, 3, 4, 5, 7, 8, 9, 16, 512),
      all mvsc values (0.25..1.0), and PreGain ramps (-6 dB, etc.).
"""

from __future__ import annotations

import array
import ctypes
import math
from typing import Sequence

from mac_primitives import f32, libm, vsmul

_libm_fma = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libm_fma.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_libm_fma.fmaf.restype = ctypes.c_float
_fmaf = _libm_fma.fmaf

_accel = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
_accel.vDSP_vgen.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_long,
    ctypes.c_ulong,
]
_accel.vDSP_vgen.restype = None


def _vdsp_vgen(start: float, end: float, n: int) -> array.array:
    out = array.array("f", [0.0]) * n
    a = ctypes.c_float(start)
    b = ctypes.c_float(end)
    buf = (ctypes.c_float * n).from_buffer(out)
    _accel.vDSP_vgen(ctypes.byref(a), ctypes.byref(b), buf, 1, n)
    return out


class Stage06VolumeTaper:
    def __init__(self, custom_curve_db: Sequence[float], sample_rate: float = 48000.0):
        assert len(custom_curve_db) == 17
        self.curve_db = [float(x) for x in custom_curve_db]
        self.sr = float(sample_rate)
        self.r = libm.expf(f32(-1.0 / (self.sr / 600.0)))
        self.b = f32(1.0 - self.r)

        # Precompute 3-tier TDF-II tables in float64 from float32 (b, r), cast to float32
        rd = float(self.r)
        bd = float(self.b)
        hd = [0.0] * 8
        c1d = [0.0] * 8
        z1d = 0.0
        for i in range(8):
            xi = 1.0 if i == 0 else 0.0
            out = bd * xi + z1d
            z1d = rd * out
            hd[i] = out
        c1d[0] = 1.0
        for i in range(1, 8):
            c1d[i] = rd * c1d[i - 1]
        self.H = tuple(f32(v) for v in hd)
        self.C1 = tuple(f32(v) for v in c1d)

        self.g_cur: float | None = None
        self.g_state: float | None = None  # last smoothed output y_last
        self.z1: float | None = None       # TDF-II delay state = r * y_last
        self.block_idx = 0

    def eval_curve_gain_f32(self, mvsc: float) -> float:
        v = f32(mvsc)
        scaled = f32(v * 16.0)
        idx = min(max(int(math.floor(scaled)), 0), 15)
        frac = f32(scaled - idx)
        c0 = f32(self.curve_db[idx])
        c1 = f32(self.curve_db[idx + 1])
        db_f32 = _fmaf(frac, f32(c1 - c0), c0)
        ln10_20 = f32(math.log(10.0) / 20.0)
        return libm.expf(f32(db_f32 * ln10_20))

    def eval_pregain_f32(self, pregain_db: float) -> float:
        if pregain_db == 0.0:
            return f32(1.0)
        return libm.expf(f32(pregain_db * math.log(10.0) / 20.0))

    def _needs_smoothing(self, g_target: float) -> bool:
        if self.block_idx == 0 or self.g_cur != g_target:
            return True
        y_last = self.g_state
        if y_last is None:
            return True
        if g_target > 0.0 and y_last > 0.0:
            return abs(20.0 * math.log10(y_last / g_target)) >= 0.01
        return abs(y_last - g_target) > 1e-6

    def _smooth_block(self, g_start: float, g_end: float, n: int) -> array.array:
        if n <= 1:
            ramp = [g_start] * n
        elif g_start == g_end:
            ramp = [g_end] * n
        else:
            ramp = _vdsp_vgen(g_start, g_end, n)

        r, b = self.r, self.b
        H, C1 = self.H, self.C1
        z1 = self.z1 if self.z1 is not None else f32(r * g_start)
        out = array.array("f", [0.0]) * n
        i = 0

        # 8-wide tier (0 ULP exact on all 8 lanes)
        while i + 8 <= n:
            x0 = ramp[i]
            x1 = ramp[i + 1]
            x2 = ramp[i + 2]
            x3 = ramp[i + 3]
            x4 = ramp[i + 4]
            x5 = ramp[i + 5]
            x6 = ramp[i + 6]
            x7 = ramp[i + 7]

            # Lanes 0..3
            out[i + 0] = _fmaf(C1[0], z1, f32(H[0] * x0))
            out[i + 1] = _fmaf(C1[1], z1, _fmaf(H[0], x1, f32(H[1] * x0)))
            out[i + 2] = _fmaf(C1[2], z1, _fmaf(H[0], x2, _fmaf(H[1], x1, f32(H[2] * x0))))
            out[i + 3] = _fmaf(C1[3], z1, _fmaf(H[0], x3, _fmaf(H[1], x2, _fmaf(H[2], x1, f32(H[3] * x0)))))

            # Lanes 4..7: A = (x0..x3, C1*z1), B = (x4..xk), y = A + B
            a4 = _fmaf(C1[4], z1, _fmaf(H[1], x3, _fmaf(H[2], x2, _fmaf(H[3], x1, f32(H[4] * x0)))))
            b4 = f32(H[0] * x4)
            out[i + 4] = f32(a4 + b4)

            a5 = _fmaf(C1[5], z1, _fmaf(H[2], x3, _fmaf(H[3], x2, _fmaf(H[4], x1, f32(H[5] * x0)))))
            b5 = _fmaf(H[0], x5, f32(H[1] * x4))
            out[i + 5] = f32(a5 + b5)

            a6 = _fmaf(C1[6], z1, _fmaf(H[3], x3, _fmaf(H[4], x2, _fmaf(H[5], x1, f32(H[6] * x0)))))
            b6 = _fmaf(H[0], x6, _fmaf(H[1], x5, f32(H[2] * x4)))
            out[i + 6] = f32(a6 + b6)

            a7 = _fmaf(C1[7], z1, _fmaf(H[4], x3, _fmaf(H[5], x2, _fmaf(H[6], x1, f32(H[7] * x0)))))
            b7 = _fmaf(H[0], x7, _fmaf(H[1], x6, _fmaf(H[2], x5, f32(H[3] * x4))))
            out[i + 7] = f32(a7 + b7)

            z1 = f32(r * out[i + 7])
            i += 8

        # 4-wide tier (0 ULP exact on all 4 lanes)
        while i + 4 <= n:
            x0 = ramp[i]
            x1 = ramp[i + 1]
            x2 = ramp[i + 2]
            x3 = ramp[i + 3]
            out[i + 0] = _fmaf(C1[0], z1, f32(H[0] * x0))
            out[i + 1] = _fmaf(C1[1], z1, _fmaf(H[0], x1, f32(H[1] * x0)))
            out[i + 2] = _fmaf(C1[2], z1, _fmaf(H[0], x2, _fmaf(H[1], x1, f32(H[2] * x0))))
            out[i + 3] = _fmaf(C1[3], z1, _fmaf(H[0], x3, _fmaf(H[1], x2, _fmaf(H[2], x1, f32(H[3] * x0)))))
            z1 = f32(r * out[i + 3])
            i += 4

        # Scalar tail (0 ULP exact for bs < 4 and tail samples)
        while i < n:
            y = _fmaf(b, ramp[i], z1)
            z1 = f32(r * y)
            out[i] = y
            i += 1

        self.z1 = z1
        self.g_state = out[n - 1] if n > 0 else self.g_state
        return out

    def process_interleaved(
        self,
        samples: array.array,
        n_ch: int,
        mvsc: float,
        block_size: int = 512,
        pregain_db: float = 0.0,
    ) -> array.array:
        g_target = f32(self.eval_curve_gain_f32(mvsc) * self.eval_pregain_f32(pregain_db))
        n_frames = len(samples) // n_ch
        out = array.array("f", [0.0]) * len(samples)

        if self.g_cur is None:
            # First block initializes from mvsc gain (ramps from mvsc gain if PreGain != 0)
            self.g_cur = self.eval_curve_gain_f32(mvsc)
            self.g_state = self.g_cur
            self.z1 = f32(self.r * self.g_cur)

        pos = 0
        while pos < n_frames:
            n = min(block_size, n_frames - pos)
            if self._needs_smoothing(g_target):
                g_buf = self._smooth_block(self.g_cur, g_target, n)
                self.g_cur = g_target
                for k in range(n):
                    gk = g_buf[k]
                    base = (pos + k) * n_ch
                    for c in range(n_ch):
                        out[base + c] = f32(samples[base + c] * gk)
            else:
                # Steady-state exact scalar multiply (0 ULP byte-exact)
                self.g_state = g_target
                self.z1 = f32(self.r * g_target)
                sl = samples[pos * n_ch : (pos + n) * n_ch]
                out[pos * n_ch : (pos + n) * n_ch] = vsmul(sl, g_target)
            pos += n
            self.block_idx += 1
        return out
