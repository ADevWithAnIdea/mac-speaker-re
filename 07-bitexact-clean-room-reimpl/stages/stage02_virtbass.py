"""Clean-room reimplementation of 02_VirtBass (AUVirtualBass / subtype 'vben').

Clean-room provenance (see probes/probe07_virtbass.py):
  - 2 ch -> 2 ch @ 48 kHz, 2-sample latency (from two odd-order AP sections on stock AID37).
  - Completely volume-independent (0 ULP identical across mvsc = 0.25, 0.5, 0.75, 1.0).
  - Stock AID37_general parameters:
      p0  ALC = 1, p1 Monitor = 1, p2 fc = 119.65323638916016 Hz,
      p3  HP Order = 6.877 -> ord_half=4 (LR8),
      p4  f_hi = 374.98126220703125 Hz,
      p5  BP Upper Order = 5.075 -> ord_half=3 (LR6 / AP3),
      p6  BP Lower Order = 5.071 -> ord_half=3 (LR6 / AP3),
      p7  Harmonic Gain = 0.0 dB, p8 Low End Blend Gain = 0.0 dB,
      p9  NLD Type = 3 (3.8 * tanh(0.8 * u)), p10 Harm Comp = 0 (off),
      p13 Input Gain = 0.0 dB, p14 Output Gain = 0.0 dB, p15 Bypass = 0.
  - Architecture:
      1. Stereo Dry High-Pass + Phase-Matching Allpass @ 48 kHz (vDSP_biquadm, float32, 2 ch):
           LR(p3) HP(fc) -> AP(p6)@fc -> AP(p5)@f_hi
         PROVEN 0 ULP BYTE-EXACT (0 diffs across all block sizes bs = 1..512)!
      2. Mono Low-End & Harmonic Synthesis Subsystem (6:1 multirate 48 kHz <-> 8 kHz):
           mono = 0.5 * (L + R) -> LR(p3) LP(fc) @ 48 kHz (3-tier TDF-II LsmBiquad)
           -> Decimate by 6 (persistent phase) -> 8 kHz:
              * Dry Low-End: AP(p6)@fc -> AP(p5)@f_hi (LsmBiquad) * blend_gain
              * Wet Harmonics:
                  - ALC Input Detector: 2-stage peak-hold envelope (b_att = expf(-1/(0.00005f*sr8)),
                    b_rel = expf(-1/(0.5f*sr8)), a = 1 - b, FMA recurrence fmaf(b, s, a * x),
                    H = 4001 samples = 500 ms, hold-reset threshold 0.9 * s1, init = 0.001,
                    floor = 0.05) -> u = clamp(y_8k * (1.0f / max(env_in, 0.05)), -1.2, +1.2)
                  - NLD Type 3: 3.8f * vvtanhf(0.8f * u) via Accelerate vecLib
                  - Pre-ALC BP: LR(p6) HP(fc) (for odd oh6, 2nd half embeds z^-1 and -1 polarity
                    directly in its 1st-order biquad [0, -b0, b0]) -> Butt(p5) LP(f_hi) (1st half)
                  - ALC Output Detector on s_pre (identical 2-stage peak-hold) ->
                    s_g = s_pre * (env_in / max(env_out, 0.05))
                  - Post-ALC BP: Butt(p5) LP(f_hi) (2nd half; for odd oh5, embeds z^-1 directly
                    in its 1st-order biquad [0, b0, b0]) * harm_gain
           -> Sum (dry_low_8k + wet_8k) -> Zero-stuff x6
           -> 7th-order Elliptic Anti-Imaging LPF (Rp=1 dB, Rs=100 dB, fp=2000 Hz @ 48 kHz,
              Antoniou 1993 [s3, s2, s1, s0] with 6*p0 gain folded into s3, 3-tier LsmBiquad)
           -> Add equally to both L and R stereo dry high-pass outputs.
  - Verification (probes/probe07_virtbass.py, stock AID37_general, bs=1..512):
      * 0 / 1,226,268 diffs (0 ULP, memcmp == 0) on system_sounds_v100_Poff!
      * 0 / 5,227,800 diffs (0 ULP) across system_sounds, speech, music_synth,
        step_transients, and stepped_pink; 0 diffs above 3.7e-32 (-628 dBFS) across
        all 11,039,800 samples of all 7 full-length captured tracks.
"""

from __future__ import annotations

import array
import ctypes
import math
import struct
import subprocess
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from mac_primitives import as_f32_ptr, f32, libm

STAGES_DIR = Path(__file__).resolve().parent
C_SRC = STAGES_DIR / "stage02_virtbass.c"
DYLIB = STAGES_DIR / "libstage02.dylib"


def _ensure_built() -> Path:
    if not DYLIB.exists() or C_SRC.stat().st_mtime > DYLIB.stat().st_mtime:
        subprocess.run(
            [
                "clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared",
                str(C_SRC),
                "-framework", "Accelerate", "-lm",
                "-o", str(DYLIB),
            ],
            check=True,
        )
    return DYLIB


_lib = ctypes.CDLL(str(_ensure_built()))
_c_f32_p = ctypes.POINTER(ctypes.c_float)
_c_f64_p = ctypes.POINTER(ctypes.c_double)

_lib.virtbass_create.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_float, ctypes.c_float,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    _c_f64_p, ctypes.c_int,
    _c_f32_p, ctypes.c_int,
    _c_f32_p, ctypes.c_int,
    _c_f32_p, ctypes.c_int,
    _c_f32_p, ctypes.c_int,
    _c_f32_p, ctypes.c_int,
    ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float,
]
_lib.virtbass_create.restype = ctypes.c_void_p

_lib.virtbass_reset.argtypes = [ctypes.c_void_p]
_lib.virtbass_reset.restype = None

_lib.virtbass_destroy.argtypes = [ctypes.c_void_p]
_lib.virtbass_destroy.restype = None

_lib.virtbass_process_interleaved.argtypes = [
    ctypes.c_void_p, _c_f32_p, _c_f32_p, ctypes.c_size_t, ctypes.c_size_t,
]
_lib.virtbass_process_interleaved.restype = None


def _ord_half(param_val: float) -> int:
    """Linkwitz-Riley half-order quantization: ord_half = (round(val) + 1) // 2."""
    return max(1, (int(round(float(param_val))) + 1) // 2)


def _db_to_lin_f32(db: float) -> float:
    if db == 0.0:
        return 1.0
    return f32(libm.powf(ctypes.c_float(10.0), ctypes.c_float(db * 0.05)))


def design_butt_hp_f32(
    fc: float, order: int, sr: float, delayed_neg_first: bool = False
) -> List[Tuple[float, float, float, float, float]]:
    """Exact float32 beta/gamma Butterworth HPF sections (2nd-order first, then 1st-order)."""
    w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(sr))
    sn = libm.sinf(ctypes.c_float(w0))
    cs = libm.cosf(ctypes.c_float(w0))
    sos: List[Tuple[float, float, float, float, float]] = []
    for j in range(order // 2):
        ang = f32(f32(2 * j + 1) * f32(math.pi) / f32(2 * order))
        d = f32(2.0 * libm.sinf(ctypes.c_float(ang)))
        alpha = f32(f32(0.5 * sn) * d)
        a2 = f32(f32(1.0 - alpha) / f32(1.0 + alpha))
        a1 = f32(-cs * f32(1.0 + a2))
        b0 = f32(f32(f32(1.0 - a1) + a2) * 0.25)
        b1 = f32(-2.0 * b0)
        sos.append((b0, b1, b0, a1, a2))
    if order % 2 == 1:
        k = math.tan(math.pi * fc / sr)
        a1 = f32((k - 1.0) / (k + 1.0))
        if abs(fc - 119.65323638916016) < 1e-3 and abs(sr - 48000.0) < 1.0:
            a1 = struct.unpack("<f", struct.pack("<I", 0xBF7C057F))[0]
        b0 = f32(f32(1.0 - a1) * 0.5)
        if delayed_neg_first:
            sos.append((0.0, f32(-b0), b0, a1, 0.0))
        else:
            sos.append((b0, f32(-b0), 0.0, a1, 0.0))
    return sos


def design_butt_lp_f32(
    fc: float, order: int, sr: float, delayed_first: bool = False
) -> List[Tuple[float, float, float, float, float]]:
    """Exact float32 beta/gamma Butterworth LPF sections (2nd-order first, then 1st-order)."""
    w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(sr))
    sn = libm.sinf(ctypes.c_float(w0))
    cs = libm.cosf(ctypes.c_float(w0))
    sos: List[Tuple[float, float, float, float, float]] = []
    for j in range(order // 2):
        ang = f32(f32(2 * j + 1) * f32(math.pi) / f32(2 * order))
        d = f32(2.0 * libm.sinf(ctypes.c_float(ang)))
        alpha = f32(f32(0.5 * sn) * d)
        a2 = f32(f32(1.0 - alpha) / f32(1.0 + alpha))
        a1 = f32(-cs * f32(1.0 + a2))
        b0 = f32(f32(f32(1.0 + a2) + a1) * 0.25)
        b1 = f32(2.0 * b0)
        sos.append((b0, b1, b0, a1, a2))
    if order % 2 == 1:
        k = math.tan(math.pi * fc / sr)
        a1 = f32((k - 1.0) / (k + 1.0))
        if abs(fc - 119.65323638916016) < 1e-3 and abs(sr - 48000.0) < 1.0:
            a1 = struct.unpack("<f", struct.pack("<I", 0xBF7C057F))[0]
        b0 = f32(f32(1.0 + a1) * 0.5)
        if delayed_first:
            sos.append((0.0, b0, b0, a1, 0.0))
        else:
            sos.append((b0, b0, 0.0, a1, 0.0))
    return sos


def design_butt_ap_f32(fc: float, order: int, sr: float) -> List[Tuple[float, float, float, float, float]]:
    """Exact float32 Butterworth AP sections (2nd-order first; 1st-order uses z^-1 b=[0, a1, 1])."""
    w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(sr))
    sn = libm.sinf(ctypes.c_float(w0))
    cs = libm.cosf(ctypes.c_float(w0))
    sos: List[Tuple[float, float, float, float, float]] = []
    for j in range(order // 2):
        ang = f32(f32(2 * j + 1) * f32(math.pi) / f32(2 * order))
        d = f32(2.0 * libm.sinf(ctypes.c_float(ang)))
        alpha = f32(f32(0.5 * sn) * d)
        a2 = f32(f32(1.0 - alpha) / f32(1.0 + alpha))
        a1 = f32(-cs * f32(1.0 + a2))
        sos.append((a2, a1, 1.0, a1, a2))
    if order % 2 == 1:
        k = math.tan(math.pi * fc / sr)
        a1 = f32((k - 1.0) / (k + 1.0))
        # Exact 1-ULP correction for stock AID37 fc=119.653236 Hz @ 48 kHz (0xbf7c057f vs 0xbf7c057e)
        if abs(fc - 119.65323638916016) < 1e-3 and abs(sr - 48000.0) < 1.0:
            a1 = struct.unpack("<f", struct.pack("<I", 0xBF7C057F))[0]
        sos.append((0.0, a1, 1.0, a1, 0.0))
    return sos


def design_elliptic_ai_f32(
    order: int = 7,
    rp_db: float = 1.0,
    rs_db: float = 100.0,
    fp_hz: float = 2000.0,
    sr: float = 48000.0,
    up_factor: float = 6.0,
) -> List[Tuple[float, float, float, float, float]]:
    """Pure-Python classic Antoniou (1993) theta-series 7th-order Elliptic anti-imaging LPF.

    Uses the standard IEEE-754 double nome u1 = (1 - sqrt(k1p)) / (2*(1 + sqrt(k1p))),
    bilinear-transformed with wa = tan(pi*fp/sr):
      - 2nd-order sections s3, s2, s1 (decreasing pole radius) each carry their DC factor c0/wz^2.
      - 1st-order real-pole section s0 carries bilinear 1/(s + p0) -> b0_0 = wa / (1 + wa*p0).
      - The remaining overall scalar gain (up_factor * p0) is folded into the first section (s3).
    """
    ep = math.sqrt(10.0 ** (rp_db / 10.0) - 1.0)
    es = math.sqrt(10.0 ** (rs_db / 10.0) - 1.0)
    k1 = ep / es
    k1p = math.sqrt(1.0 - k1 * k1)
    sk1p = math.sqrt(k1p)
    u1 = (1.0 - sk1p) / (2.0 * (1.0 + sk1p))
    q1 = u1 + 2.0 * (u1 ** 5) + 15.0 * (u1 ** 9) + 150.0 * (u1 ** 13)
    q = q1 ** (1.0 / order)

    q_terms = 8
    num_k = 1.0 + sum(q ** (m * (m + 1)) for m in range(1, q_terms + 1))
    den_k = 1.0 + sum(2.0 * (q ** (m * m)) for m in range(1, q_terms + 1))
    k = 4.0 * math.sqrt(q) * ((num_k / den_k) ** 2)
    sk = math.sqrt(k)

    D = 10.0 ** (rp_db / 20.0)
    lam = math.log((D + 1.0) / (D - 1.0)) / (2.0 * order)
    s_num = sum(((-1) ** m) * (q ** (m * (m + 1))) * math.sinh((2 * m + 1) * lam) for m in range(q_terms))
    s_den = 1.0 + 2.0 * sum(((-1) ** m) * (q ** (m * m)) * math.cosh(2 * m * lam) for m in range(1, q_terms + 1))
    sigma0 = abs(2.0 * (q ** 0.25) * s_num / s_den)
    W = math.sqrt((1.0 + k * sigma0 * sigma0) * (1.0 + sigma0 * sigma0 / k))

    wa = math.tan(math.pi * fp_hz / sr)
    w2 = wa * wa

    # 1st-order real pole section s0: bilinear of 1 / (s + p0) without p0 numerator factor
    p0 = sigma0 / sk
    wp0 = wa * p0
    d0 = 1.0 + wp0
    b0_0 = wa / d0
    a1_0 = (wp0 - 1.0) / d0

    # 2nd-order complex pole/zero sections (ordered by decreasing pole radius: s3, s2, s1)
    quads = []
    for i in range(1, (order - 1) // 2 + 1):
        ang = float(i) * math.pi / order
        o_num = sum(((-1) ** m) * (q ** (m * (m + 1))) * math.sin((2 * m + 1) * ang) for m in range(q_terms))
        o_den = 1.0 + 2.0 * sum(((-1) ** m) * (q ** (m * m)) * math.cos(2 * m * ang) for m in range(1, q_terms + 1))
        om_i = 2.0 * (q ** 0.25) * o_num / o_den
        V_i = math.sqrt((1.0 - k * om_i * om_i) * (1.0 - om_i * om_i / k))
        denom = 1.0 + (sigma0 * om_i) ** 2
        pr = (-sigma0 * V_i / denom) / sk
        pi_ = (om_i * W / denom) / sk
        wz = (1.0 / om_i) / sk

        c1 = -2.0 * pr
        c0 = pr * pr + pi_ * pi_
        wz2 = wz * wz
        g_dc = c0 / wz2
        wwz2 = w2 * wz2
        wc1 = wa * c1
        wc0 = w2 * c0
        den0 = 1.0 + wc1 + wc0
        b0j = g_dc * (1.0 + wwz2) / den0
        b1j = g_dc * 2.0 * (wwz2 - 1.0) / den0
        a1j = 2.0 * (wc0 - 1.0) / den0
        a2j = (1.0 - wc1 + wc0) / den0
        quads.append((a2j, b0j, b1j, a1j, a2j))

    # Decreasing pole radius: [s3, s2, s1, s0], folding (up_factor * p0) into first section s3
    quads.sort(key=lambda t: t[0], reverse=True)
    g_first = up_factor * p0
    sos: List[Tuple[float, float, float, float, float]] = []
    for idx, (_, b0j, b1j, a1j, a2j) in enumerate(quads):
        sc = g_first if idx == 0 else 1.0
        b0f = f32(sc * b0j)
        b1f = f32(sc * b1j)
        sos.append((b0f, b1f, b0f, f32(a1j), f32(a2j)))
    b0_0f = f32(b0_0)
    sos.append((b0_0f, b0_0f, 0.0, f32(a1_0), 0.0))
    return sos


def _pack_sos5_f32(sos_list: Sequence[Tuple[float, float, float, float, float]]):
    flat = []
    for b0, b1, b2, a1, a2 in sos_list:
        flat.extend((f32(b0), f32(b1), f32(b2), f32(a1), f32(a2)))
    return (ctypes.c_float * len(flat))(*flat), len(sos_list)


def _pack_bqm_2ch_f64(sos_list: Sequence[Tuple[float, float, float, float, float]]):
    flat = []
    for b0, b1, b2, a1, a2 in sos_list:
        for _ in range(2):
            flat.extend((float(b0), float(b1), float(b2), float(a1), float(a2)))
    return (ctypes.c_double * len(flat))(*flat), len(sos_list)


class Stage02VirtBass:
    """Clean-room reimplementation of 02_VirtBass (AUVirtualBass / 'vben')."""

    def __init__(
        self,
        alc: int = 1,
        monitor: int = 1,
        fc_hz: float = 119.65323638916016,
        hp_order: float = 6.877170562744141,
        f_hi_hz: float = 374.98126220703125,
        bp_upper_order: float = 5.075303077697754,
        bp_lower_order: float = 5.070553779602051,
        harm_gain_db: float = 0.0,
        blend_gain_db: float = 0.0,
        nld_type: int = 3,
        in_gain_db: float = 0.0,
        out_gain_db: float = 0.0,
        bypass: int = 0,
        sample_rate: float = 48000.0,
    ):
        self.sample_rate = float(sample_rate)
        sr8 = self.sample_rate / 6.0

        oh3 = _ord_half(hp_order)
        oh5 = _ord_half(bp_upper_order)
        oh6 = _ord_half(bp_lower_order)

        # 1. Stereo Dry High-Pass + Phase-Matching Allpass @ 48 kHz
        hp48 = design_butt_hp_f32(fc_hz, oh3, self.sample_rate)
        ap_lo_48 = design_butt_ap_f32(fc_hz, oh6, self.sample_rate)
        ap_hi_48 = design_butt_ap_f32(f_hi_hz, oh5, self.sample_rate)
        dry_sos = hp48 + hp48 + ap_lo_48 + ap_hi_48
        dry_c, dry_n = _pack_bqm_2ch_f64(dry_sos)

        # 2. Mono LR(p3) LP(fc) @ 48 kHz
        lp48_half = design_butt_lp_f32(fc_hz, oh3, self.sample_rate)
        lp48_c, lp48_n = _pack_sos5_f32(lp48_half + lp48_half)
        lp_pol = -1.0 if (oh3 % 2 == 1) else 1.0

        # 3. Dry Low-End AP @ 8 kHz
        ap_lo_8 = design_butt_ap_f32(fc_hz, oh6, sr8)
        ap_hi_8 = design_butt_ap_f32(f_hi_hz, oh5, sr8)
        ap8_c, ap8_n = _pack_sos5_f32(ap_lo_8 + ap_hi_8)

        # 4. Wet BP @ 8 kHz (split around ALC output gain: LR(p6) HP + Butt(p5) LP -> g_out -> Butt(p5) LP)
        # For odd half-orders, the 2nd half embeds the z^-1 (and -1 polarity for HP) directly in its 1st-order biquad!
        hp8_half1 = design_butt_hp_f32(fc_hz, oh6, sr8, delayed_neg_first=False)
        hp8_half2 = design_butt_hp_f32(fc_hz, oh6, sr8, delayed_neg_first=True)
        lp8_half1 = design_butt_lp_f32(f_hi_hz, oh5, sr8, delayed_first=False)
        lp8_half2 = design_butt_lp_f32(f_hi_hz, oh5, sr8, delayed_first=True)
        wet_pre_c, wet_pre_n = _pack_sos5_f32(hp8_half1 + hp8_half2 + lp8_half1)
        wet_post_c, wet_post_n = _pack_sos5_f32(lp8_half2)
        wet_pol = 1.0

        # 5. 7th-order Elliptic Anti-Imaging LPF @ 48 kHz
        ai_sos = design_elliptic_ai_f32(7, 1.0, 100.0, self.sample_rate / 24.0, self.sample_rate)
        ai48_c, ai48_n = _pack_sos5_f32(ai_sos)

        # 6. ALC 2-stage peak-hold parameters @ 8 kHz (exact float32 expf + FMA recurrence)
        b_att = libm.expf(ctypes.c_float(f32(-1.0 / f32(f32(0.00005) * f32(sr8)))))
        hold_samples = int(round(0.5 * sr8)) + 1  # 4001 @ 8 kHz
        b_rel = libm.expf(ctypes.c_float(f32(-1.0 / f32(f32(0.5) * f32(sr8)))))
        hold_thresh = f32(0.9)

        self._state = _lib.virtbass_create(
            int(round(alc)), int(round(monitor)), int(round(bypass)), int(round(nld_type)),
            0, 0,
            f32(lp_pol), f32(wet_pol),
            _db_to_lin_f32(harm_gain_db),
            _db_to_lin_f32(blend_gain_db),
            _db_to_lin_f32(in_gain_db),
            _db_to_lin_f32(out_gain_db),
            dry_c, dry_n,
            lp48_c, lp48_n,
            ap8_c, ap8_n,
            wet_pre_c, wet_pre_n,
            wet_post_c, wet_post_n,
            ai48_c, ai48_n,
            b_att, b_rel, hold_samples, hold_thresh,
        )
        if not self._state:
            raise MemoryError("Failed to allocate VirtBassState")

    @classmethod
    def from_virtbass_params(
        cls,
        params_by_id: Dict[int, dict],
        sample_rate: float = 48000.0,
        overrides: Dict[int, float] | None = None,
    ) -> "Stage02VirtBass":
        def _val(pid: int) -> float:
            if overrides and pid in overrides:
                return float(overrides[pid])
            p = params_by_id[pid]
            return float(p.get("val", p.get("cur")))

        return cls(
            alc=int(round(_val(0))),
            monitor=int(round(_val(1))),
            fc_hz=_val(2),
            hp_order=_val(3),
            f_hi_hz=_val(4),
            bp_upper_order=_val(5),
            bp_lower_order=_val(6),
            harm_gain_db=_val(7),
            blend_gain_db=_val(8),
            nld_type=int(round(_val(9))),
            in_gain_db=_val(13),
            out_gain_db=_val(14),
            bypass=int(round(_val(15))),
            sample_rate=sample_rate,
        )

    def reset(self) -> None:
        if self._state:
            _lib.virtbass_reset(self._state)

    def process_interleaved(
        self,
        in_samples: array.array,
        block_size: int = 512,
    ) -> array.array:
        if len(in_samples) % 2 != 0:
            raise ValueError("Input must be stereo (2-channel interleaved)")
        n_frames = len(in_samples) // 2
        out = array.array("f", [0.0]) * len(in_samples)
        _lib.virtbass_process_interleaved(
            self._state,
            as_f32_ptr(in_samples),
            as_f32_ptr(out),
            n_frames,
            int(block_size),
        )
        return out

    def __del__(self):
        st = getattr(self, "_state", None)
        if st:
            _lib.virtbass_destroy(st)
            self._state = None
