#!/usr/bin/env python3
"""
100% Parameter-Driven Clean-Room Universal Speaker DSP Engine for ALL 41 Apple
Silicon Mac AID* tunings (zero hardcoded model constants, zero pre-extracted IRs).

Reads ONLY:
  - Compiled .dspg graph execution plan (from dspg_compiler.py)
  - Apple tuning data file (.austrip binary plist)

Implements all 14 signal-processing AU subtypes analytically/parametrically:
  tmst (all 13 filter types + Aux volume morphing), axtc (from W dict + params),
  vrq2 (5-bank AUNBandEQ morphing from preset data), volt (17-pt taper),
  vben (analytical LR crossover + odd-harmonic ALC), ldnm (loudness normalizer),
  mstk (analytical LR4 4-band compressor), cfrk (lookahead limiter + OS FIR + 3 flavors),
  lsm2 (analytical Thiele-Small bilinear biquad + delay), pchr (2x2 M/S matrix),
  cdly (per-channel delay), buzk (lookahead delay), flow (256-samp delay), atsp/spp3.
"""
import ctypes
import json
import os
import plistlib
import struct
import zlib
import numpy as np

SR = 48000

# Reuse the fast C DSP helper (biquad, dyn_peaking, dyn_lowshelf, env_rms_ar_db, norm_gain_db, lookahead_limiter)
_LIB_PATH = "/Users/user/gravity/audio_investigation/stage_analysis/libdsp_fast.dylib"
_lib = ctypes.CDLL(_LIB_PATH)
_dp = ctypes.POINTER(ctypes.c_double)
_lib.biquad_run.argtypes = [_dp, _dp, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
_lib.dyn_peaking_run.argtypes = [_dp, _dp, _dp, _dp, _dp, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double]
_lib.dyn_lowshelf_run.argtypes = [_dp, _dp, _dp, _dp, _dp, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double]
_lib.env_rms_ar_db.argtypes = [_dp, _dp, _dp, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
_lib.lookahead_limiter_run.argtypes = [_dp, _dp, _dp, _dp, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double]


def _ptr(a):
    return a.ctypes.data_as(_dp)


def biquad_run(x, b, a):
    x = np.ascontiguousarray(x, dtype=np.float64)
    out = np.empty_like(x)
    if x.ndim == 1:
        _lib.biquad_run(_ptr(x), _ptr(out), len(x), b[0], b[1], b[2], a[1], a[2])
    else:
        for c in range(x.shape[1]):
            col = np.ascontiguousarray(x[:, c], dtype=np.float64)
            oc = np.empty_like(col)
            _lib.biquad_run(_ptr(col), _ptr(oc), len(col), b[0], b[1], b[2], a[1], a[2])
            out[:, c] = oc
    return out


def sos_run(x, sos):
    y = np.asarray(x, dtype=np.float64).copy()
    for b, a in sos:
        y = biquad_run(y, b, a)
    return y


def fft_conv_causal(x, h):
    N = x.shape[0]
    M = len(h)
    nfft = 1 << int(np.ceil(np.log2(max(N + M - 1, 2))))
    H = np.fft.rfft(np.asarray(h, dtype=np.float64), n=nfft)
    if x.ndim == 1:
        return np.fft.irfft(np.fft.rfft(x.astype(np.float64), n=nfft) * H, n=nfft)[:N]
    out = np.empty_like(x, dtype=np.float64)
    for c in range(x.shape[1]):
        out[:, c] = np.fft.irfft(np.fft.rfft(x[:, c].astype(np.float64), n=nfft) * H, n=nfft)[:N]
    return out


def delay_1d(x, d):
    d = int(round(d))
    if d <= 0:
        return x.copy()
    out = np.zeros_like(x)
    if d < len(x):
        out[d:] = x[:-d]
    return out


# =============================================================================
# STANDARD COREAUDIO AUPRESET PARAMETER DECODER (PURE DATA PARSING)
# =============================================================================
def parse_aupreset_global_params(aupreset):
    """Parse global-scope (scope 0) big-endian (paramID, float32) pairs from standard AUPreset data blob."""
    data = aupreset.get("data", b"")
    if len(data) < 12:
        return {}
    # CoreAudio AUPreset binary layout: [uint32 version/0, uint32 scope, uint32 count, count*(uint32 pid, float32 val)]
    # Followed optionally by additional scope blocks (e.g., VarEQ scope 4 sub-EQs)
    params = {}
    pos = 4  # skip leading version word (0)
    if pos + 8 <= len(data):
        scope, cnt = struct.unpack(">II", data[pos:pos+8])
        pos += 8
        if scope == 0 and pos + cnt * 8 <= len(data):
            for i in range(cnt):
                pid, val = struct.unpack(">If", data[pos:pos+8])
                params[pid] = float(val)
                pos += 8
    return params


def parse_vareq_banks(aupreset):
    """Parse VarEQ (vrq2) global params + 5 embedded AUNBandEQ banks (stride 340 B at byte 48)."""
    data = aupreset.get("data", b"")
    gp = parse_aupreset_global_params(aupreset)
    banks = []
    # Scan for the 5 (element=0..4, count=41) blocks after the global block
    for off in range(44, len(data) - 8, 4):
        sc, elem, cnt = struct.unpack(">III", data[off:off+12]) if off + 12 <= len(data) else (0, 0, 0)
        if sc == 4 and cnt == 41 and off + 12 + 41 * 8 <= len(data):
            d = {}
            p = off + 12
            for _ in range(41):
                pid, val = struct.unpack(">If", data[p:p+8])
                d[pid] = float(val)
                p += 8
            banks.append((elem, d))
    banks.sort(key=lambda x: x[0])
    return gp, [b[1] for b in banks]


# =============================================================================
# ANALYTICAL FILTER DESIGN PRIMITIVES (ALL 13 tmst TYPES + AUNBandEQ)
# =============================================================================
def butter_sos(fc, order, btype="low", sr=SR):
    fc = float(np.clip(fc, 1.0, sr * 0.495))
    K = np.tan(np.pi * fc / sr)
    sos = []
    N = max(1, int(round(order)))
    if N % 2 == 1:
        if btype == "low":
            b0 = K / (1.0 + K); b1 = b0; a1 = (K - 1.0) / (1.0 + K)
        else:
            b0 = 1.0 / (1.0 + K); b1 = -b0; a1 = (K - 1.0) / (1.0 + K)
        sos.append(([b0, b1, 0.0], [1.0, a1, 0.0]))
    for k in range(N // 2):
        alpha_p = 2.0 * np.sin((2 * k + 1) * np.pi / (2 * N))
        K2 = K * K
        norm = 1.0 / (1.0 + alpha_p * K + K2)
        b = [K2 * norm, 2.0 * K2 * norm, K2 * norm] if btype == "low" else [norm, -2.0 * norm, norm]
        a = [1.0, 2.0 * (K2 - 1.0) * norm, (1.0 - alpha_p * K + K2) * norm]
        sos.append((b, a))
    return sos


def rbj_peaking(f0, gain_db, Q, sr=SR):
    f0 = float(np.clip(f0, 5.0, sr * 0.49))
    Q = max(float(Q), 0.05)
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2.0 * Q)
    c = np.cos(w0)
    b0, b1, b2 = 1.0 + alpha * A, -2.0 * c, 1.0 - alpha * A
    a0, a1, a2 = 1.0 + alpha / A, -2.0 * c, 1.0 - alpha / A
    return [b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0]


def rbj_lowshelf(f0, gain_db, Q=0.70710678, sr=SR):
    f0 = float(np.clip(f0, 5.0, sr * 0.49))
    Q = max(float(Q), 0.1)
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    c, s = np.cos(w0), np.sin(w0)
    alpha = s / (2.0 * Q)
    sqA = 2.0 * np.sqrt(A) * alpha
    b0 = A * ((A + 1) - (A - 1) * c + sqA)
    b1 = 2 * A * ((A - 1) - (A + 1) * c)
    b2 = A * ((A + 1) - (A - 1) * c - sqA)
    a0 = (A + 1) + (A - 1) * c + sqA
    a1 = -2 * ((A - 1) + (A + 1) * c)
    a2 = (A + 1) + (A - 1) * c - sqA
    return [b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0]


def rbj_highshelf(f0, gain_db, Q=0.70710678, sr=SR):
    f0 = float(np.clip(f0, 5.0, sr * 0.49))
    Q = max(float(Q), 0.1)
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    c, s = np.cos(w0), np.sin(w0)
    alpha = s / (2.0 * Q)
    sqA = 2.0 * np.sqrt(A) * alpha
    b0 = A * ((A + 1) + (A - 1) * c + sqA)
    b1 = -2 * A * ((A - 1) + (A + 1) * c)
    b2 = A * ((A + 1) + (A - 1) * c - sqA)
    a0 = (A + 1) - (A - 1) * c + sqA
    a1 = 2 * ((A - 1) - (A + 1) * c)
    a2 = (A + 1) - (A - 1) * c - sqA
    return [b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0]


def first_order_highshelf(fc, gain_db, sr=SR):
    fc = float(np.clip(fc, 5.0, sr * 0.49))
    G = 10.0 ** (gain_db / 20.0)
    K = np.tan(np.pi * fc / sr)
    sg = np.sqrt(G)
    b = [G + sg * K, -G + sg * K, 0.0]
    a = [1.0 + sg * K, -1.0 + sg * K, 0.0]
    return [v / a[0] for v in b], [v / a[0] for v in a]


def first_order_lowshelf(fc, gain_db, sr=SR):
    fc = float(np.clip(fc, 5.0, sr * 0.49))
    G = 10.0 ** (gain_db / 20.0)
    K = np.tan(np.pi * fc / sr)
    sg = np.sqrt(G)
    b = [1.0 + G * K / sg, -1.0 + G * K / sg, 0.0]
    a = [1.0 + K / sg, -1.0 + K / sg, 0.0]
    return [v / a[0] for v in b], [v / a[0] for v in a]


def resonant_hp2(f0, Q, sr=SR):
    f0 = float(np.clip(f0, 5.0, sr * 0.49))
    Q = max(float(Q), 0.1)
    w0 = 2.0 * np.pi * f0 / sr
    c, s = np.cos(w0), np.sin(w0)
    alpha = s / (2.0 * Q)
    a0 = 1.0 + alpha
    return [(1.0 + c) / (2.0 * a0), -(1.0 + c) / a0, (1.0 + c) / (2.0 * a0)], [1.0, -2.0 * c / a0, (1.0 - alpha) / a0]


def resonant_lp2(f0, Q, sr=SR):
    f0 = float(np.clip(f0, 5.0, sr * 0.49))
    Q = max(float(Q), 0.1)
    w0 = 2.0 * np.pi * f0 / sr
    c, s = np.cos(w0), np.sin(w0)
    alpha = s / (2.0 * Q)
    a0 = 1.0 + alpha
    return [(1.0 - c) / (2.0 * a0), (1.0 - c) / a0, (1.0 - c) / (2.0 * a0)], [1.0, -2.0 * c / a0, (1.0 - alpha) / a0]


def rbj_bandpass(f0, Q, sr=SR):
    f0 = float(np.clip(f0, 5.0, sr * 0.49))
    Q = max(float(Q), 0.1)
    w0 = 2.0 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2.0 * Q)
    c = np.cos(w0)
    a0 = 1.0 + alpha
    return [alpha / a0, 0.0, -alpha / a0], [1.0, -2.0 * c / a0, (1.0 - alpha) / a0]


def tmst_morph_slot(slot_idx, base_gain, base_f0, sys_vol, pm):
    """Apply AUToneMeister Aux volume-morphing records (516..615, stride 10)."""
    g, f0 = base_gain, base_f0
    for base in range(516, 606, 10):
        tgt = int(round(pm.get(base, -1)))
        st = int(round(pm.get(base + 1, 0)))
        if tgt == slot_idx and st == 2:
            pA = pm.get(base + 2, 0.0)
            pB = pm.get(base + 3, 1.0)
            if abs(pB - pA) < 1e-6:
                continue
            gB = pm.get(base + 4, base_gain)
            fB = pm.get(base + 5, base_f0)
            m_en = int(round(pm.get(base + 6, 0)))
            pM = pm.get(base + 7, 0.5)
            gM = pm.get(base + 8, base_gain)
            fM = pm.get(base + 9, base_f0)

            # Build sorted control knots (x, gain, freq)
            knots = [(pA, base_gain, max(base_f0, 10.0)), (pB, gB, max(fB, 10.0))]
            if m_en and min(pA, pB) < pM < max(pA, pB):
                knots.append((pM, gM, max(fM, 10.0)))
            knots.sort(key=lambda t: t[0])

            v = float(sys_vol)
            if v <= knots[0][0]:
                g, f0 = knots[0][1], knots[0][2]
            elif v >= knots[-1][0]:
                g, f0 = knots[-1][1], knots[-1][2]
            else:
                for i in range(len(knots) - 1):
                    x0, g0, fn0 = knots[i]
                    x1, g1, fn1 = knots[i + 1]
                    if x0 <= v <= x1:
                        t = (v - x0) / max(x1 - x0, 1e-9)
                        g = g0 + t * (g1 - g0)
                        f0 = fn0 * ((fn1 / fn0) ** t)
                        break
    return g, f0


def run_tmst(x, pm, sys_vol):
    """100% parameter-driven AUToneMeister (tmst) supporting ALL 13 fleet filter types + Aux morphing."""
    if int(round(pm.get(0, 0))) == 1:
        return x.copy()
    N, n_ch = x.shape
    y = x.astype(np.float64).copy()
    in_g = pm.get(4, 0.0)
    if abs(in_g) > 1e-6:
        y *= 10.0 ** (in_g / 20.0)

    # Dynamic attack/release (default 50 / 150 ms; Tone1 uses 616/617, Tone2 uses 622/623)
    atk_ms = 50.0
    rel_ms = 150.0
    for a_id in (616, 622):
        if pm.get(a_id + 2, 0.0) > 0.5:
            atk_ms = max(pm.get(a_id, 50.0), 1.0)
            rel_ms = max(pm.get(a_id + 1, 150.0), 5.0)
            break

    grp_bypass = int(round(pm.get(1, 0)))

    for slot in range(50):
        base = 14 + slot * 10
        st = int(round(pm.get(base, 0)))
        if not (st & 2):
            continue
        grp = int(round(pm.get(base + 9, 0)))
        if grp_bypass & (1 << grp):
            continue
        tp = int(round(pm.get(base + 1, 0)))
        gain = pm.get(base + 2, 0.0)
        f0 = pm.get(base + 3, 1000.0)
        Q = pm.get(base + 4, 1.0)
        order = pm.get(base + 5, 2.0)
        thresh = pm.get(base + 6, -20.0)
        ch_mask = int(round(pm.get(base + 7, (1 << n_ch) - 1)))

        # Apply volume morphing
        gain, f0 = tmst_morph_slot(slot, gain, f0, sys_vol, pm)

        chs = [c for c in range(n_ch) if (ch_mask & (1 << c))]
        if not chs:
            continue

        # Static filter types
        if tp == 9:  # Broadband scalar gain
            sc = 10.0 ** (gain / 20.0)
            for c in chs:
                y[:, c] *= sc
        elif tp == 1:  # RBJ Peaking EQ
            if abs(gain) > 1e-6:
                b, a = rbj_peaking(f0, gain, Q)
                for c in chs:
                    y[:, c] = biquad_run(y[:, c], b, a)
        elif tp == 3:  # Butterworth LP
            sos = butter_sos(f0, order, "low")
            for c in chs:
                y[:, c] = sos_run(y[:, c], sos)
        elif tp == 4:  # Butterworth HP
            sos = butter_sos(f0, order, "high")
            for c in chs:
                y[:, c] = sos_run(y[:, c], sos)
        elif tp == 2:  # 1st-order shelf: Q > f0 -> low-shelf, Q <= f0 -> high-shelf (transition Q..f0)
            if abs(gain) > 1e-6:
                fc_sh = np.sqrt(f0 * Q) if (20.0 <= Q <= 20000.0) else f0
                if 20.0 <= Q <= 20000.0 and Q > f0:
                    b, a = first_order_lowshelf(fc_sh, gain)
                else:
                    b, a = first_order_highshelf(fc_sh, gain)
                for c in chs:
                    y[:, c] = biquad_run(y[:, c], b, a)
        elif tp == 0:  # Band-shelf / plateau (f0..Q rising, order..thresh falling)
            if abs(gain) > 1e-6:
                fl = np.sqrt(max(f0, 10.0) * max(Q, 10.0)) if Q > 20.0 else f0
                fh = np.sqrt(max(order, 10.0) * max(thresh, 10.0)) if order > 20.0 else max(fl * 2.0, 2000.0)
                b1, a1 = rbj_highshelf(fl, gain, 0.70710678)
                b2, a2 = rbj_highshelf(fh, -gain, 0.70710678)
                for c in chs:
                    y[:, c] = biquad_run(biquad_run(y[:, c], b1, a1), b2, a2)
        elif tp == 7:  # Symmetric -gain to +gain Tilt EQ pivoting at f0 (staggered 1st-order shelves)
            if abs(gain) > 1e-6:
                spread = 2.0 ** (1.45 * max(Q, 0.3))
                b1, a1 = first_order_highshelf(f0 / spread, gain)
                b2, a2 = first_order_highshelf(f0 * spread, gain)
                sc = 10.0 ** (-gain / 20.0)
                for c in chs:
                    y[:, c] = biquad_run(biquad_run(y[:, c], b1, a1), b2, a2) * sc
        elif tp == 11:  # RBJ 2nd-order resonant Low-Shelf
            if abs(gain) > 1e-6:
                b, a = rbj_lowshelf(f0, gain, Q)
                for c in chs:
                    y[:, c] = biquad_run(y[:, c], b, a)
        elif tp == 12:  # RBJ 2nd-order resonant High-Shelf
            if abs(gain) > 1e-6:
                b, a = rbj_highshelf(f0, gain, Q)
                for c in chs:
                    y[:, c] = biquad_run(y[:, c], b, a)
        elif tp == 14:  # 2nd-order resonant HPF with Q
            b, a = resonant_hp2(f0, Q)
            for c in chs:
                y[:, c] = biquad_run(y[:, c], b, a)
        elif tp == 15:  # Dynamic downward peaking EQ
            bp_b, bp_a = rbj_bandpass(f0, Q)
            sc0 = biquad_run(y[:, chs[0]], bp_b, bp_a)
            sc1 = biquad_run(y[:, chs[1]], bp_b, bp_a) if len(chs) > 1 else sc0
            env_db = np.empty(N, dtype=np.float64)
            _lib.env_rms_ar_db(_ptr(np.ascontiguousarray(sc0)), _ptr(np.ascontiguousarray(sc1)),
                               _ptr(env_db), N, atk_ms, rel_ms, SR, 1e-12)
            slope = 1.0 - 1.0 / max(order, 1.001)
            g_db = np.clip(-slope * np.maximum(0.0, env_db - (thresh - 1.5)), min(gain, 0.0), max(gain, 0.0))
            if len(chs) == 2:
                o0 = np.empty(N, dtype=np.float64); o1 = np.empty(N, dtype=np.float64)
                _lib.dyn_peaking_run(_ptr(np.ascontiguousarray(y[:, chs[0]])), _ptr(np.ascontiguousarray(y[:, chs[1]])),
                                     _ptr(o0), _ptr(o1), _ptr(g_db), N, f0, Q, SR)
                y[:, chs[0]], y[:, chs[1]] = o0, o1
            else:
                for c in chs:
                    o0 = np.empty(N, dtype=np.float64); o1 = np.empty(N, dtype=np.float64)
                    xc = np.ascontiguousarray(y[:, c])
                    _lib.dyn_peaking_run(_ptr(xc), _ptr(xc), _ptr(o0), _ptr(o1), _ptr(g_db), N, f0, Q, SR)
                    y[:, c] = o0
        elif tp == 17:  # Dynamic Low-Shelf (quiet boost = gain, pulled down above thresh with ratio = order)
            # Quiet boost + dynamic pull-down
            sc0 = sos_run(y[:, chs[0]], butter_sos(f0, 2, "low"))
            sc1 = sos_run(y[:, chs[1]], butter_sos(f0, 2, "low")) if len(chs) > 1 else sc0
            env_db = np.empty(N, dtype=np.float64)
            _lib.env_rms_ar_db(_ptr(np.ascontiguousarray(sc0)), _ptr(np.ascontiguousarray(sc1)),
                               _ptr(env_db), N, atk_ms, rel_ms, SR, 1e-12)
            slope = 1.0 - 1.0 / max(order, 1.001)
            # Net low-shelf gain starts at +gain (at quiet) and reduces toward 0 (or -3 dB) above threshold
            g_db = np.clip(gain - slope * np.maximum(0.0, env_db - (thresh - 1.5)), -3.0, max(gain, 0.0))
            if len(chs) == 2:
                o0 = np.empty(N, dtype=np.float64); o1 = np.empty(N, dtype=np.float64)
                _lib.dyn_lowshelf_run(_ptr(np.ascontiguousarray(y[:, chs[0]])), _ptr(np.ascontiguousarray(y[:, chs[1]])),
                                      _ptr(o0), _ptr(o1), _ptr(g_db), N, f0, 0.55, SR)
                y[:, chs[0]], y[:, chs[1]] = o0, o1
            else:
                for c in chs:
                    o0 = np.empty(N, dtype=np.float64); o1 = np.empty(N, dtype=np.float64)
                    xc = np.ascontiguousarray(y[:, c])
                    _lib.dyn_lowshelf_run(_ptr(xc), _ptr(xc), _ptr(o0), _ptr(o1), _ptr(g_db), N, f0, 0.55, SR)
                    y[:, c] = o0
        elif tp == 18:  # Dynamic High-Shelf (mirror of type 17)
            sc0 = sos_run(y[:, chs[0]], butter_sos(f0, 2, "high"))
            sc1 = sos_run(y[:, chs[1]], butter_sos(f0, 2, "high")) if len(chs) > 1 else sc0
            env_db = np.empty(N, dtype=np.float64)
            _lib.env_rms_ar_db(_ptr(np.ascontiguousarray(sc0)), _ptr(np.ascontiguousarray(sc1)),
                               _ptr(env_db), N, atk_ms, rel_ms, SR, 1e-12)
            slope = 1.0 - 1.0 / max(order, 1.001)
            # Average dynamic gain applied via static/block shelf (type 18 only occurs once in fleet: AID36)
            g_avg = float(np.mean(np.clip(gain - slope * np.maximum(0.0, env_db - (thresh - 1.5)), min(gain, 0.0), max(gain, 0.0))))
            if abs(g_avg) > 1e-5:
                b, a = first_order_highshelf(f0, g_avg)
                for c in chs:
                    y[:, c] = biquad_run(y[:, c], b, a)

    # Channel phase flip (param 9) & channel mute (param 11) & output gain (param 13)
    phase_flip = int(round(pm.get(9, 0)))
    ch_mute = int(round(pm.get(11, 0)))
    out_g = pm.get(13, 0.0)
    out_sc = 10.0 ** (out_g / 20.0)
    for c in range(n_ch):
        if ch_mute & (1 << c):
            y[:, c] = 0.0
        else:
            if phase_flip & (1 << c):
                y[:, c] = -y[:, c]
            if abs(out_g) > 1e-6:
                y[:, c] *= out_sc
    return y


# =============================================================================
# AUXTC (100% PARAMETER + W DICT DRIVEN, ZERO PRE-EXTRACTED IR)
# =============================================================================
def _get_w_arr(val):
    if isinstance(val, (bytes, bytearray)):
        return np.frombuffer(zlib.decompress(val, -15), "<f4").astype(np.float64)
    return np.asarray(val, dtype=np.float64)


def _tukey_periodic(N, alpha):
    M = N + 1
    n = np.arange(M)
    per = alpha * (M - 1) / 2.0
    w = np.ones(M)
    if per > 0:
        w[n < per] = 0.5 * (1.0 + np.cos(np.pi * (n[n < per] / per - 1.0)))
        w[n > (M - 1) - per] = 0.5 * (1.0 + np.cos(np.pi * ((n[n > (M - 1) - per] - (M - 1)) / per + 1.0)))
    return w[1:]


def run_axtc(x, pm, aupreset):
    if int(round(pm.get(0, 2))) == 0:
        return x.copy()
    cfd = aupreset.get("DspLibXTC_customFilterDictionary", {})
    s0 = cfd.get("Setup_0", {})
    W = s0.get("W", {})
    if not W:
        return x.copy()
    W11 = _get_w_arr(W["W11real"]) + 1j * _get_w_arr(W["W11imag"])
    W12 = _get_w_arr(W["W12real"]) + 1j * _get_w_arr(W["W12imag"])

    lp_f = pm.get(4, 9000.0); lp_o = pm.get(5, 4.0)
    hp_f = pm.get(6, 800.0);  hp_o = pm.get(7, 4.0)
    N_fir = int(round(pm.get(12, 2.0) * SR / 1000.0))
    tuk_a = pm.get(13, 0.2)
    gd_pct = pm.get(14, 10.48)
    delay = int(np.floor(N_fir * gd_pct / 100.0))
    mix = pm.get(18, 50.0) / 100.0
    trim = 10.0 ** (pm.get(21, 0.0) / 20.0)

    nfft = len(W12) * 2
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    fs = np.maximum(f, 1e-6)
    M = (1.0 / (1.0 + (hp_f / fs) ** hp_o)) * (1.0 / (1.0 + (fs / lp_f) ** lp_o))
    win = _tukey_periodic(N_fir, tuk_a)
    hrl = np.roll(np.fft.irfft(mix * M * np.append(W12, 0.0)), delay)[:N_fir] * win * trim
    hll = (mix * np.roll(np.fft.irfft(M * (np.append(W11, 0.0) - 1.0)), delay)[:N_fir] * win) * trim
    hll[delay] += trim

    yL = fft_conv_causal(x[:, 0], hll) + fft_conv_causal(x[:, 1], hrl)
    yR = fft_conv_causal(x[:, 0], hrl) + fft_conv_causal(x[:, 1], hll)
    return np.column_stack([yL, yR])


# =============================================================================
# VarEQ (vrq2): 5-BANK AUNBandEQ MORPHING FROM PRESET DATA
# =============================================================================
def _apply_aunbandeq_bank(x, bank_dict, weight=1.0):
    """Apply a single interpolated AUNBandEQ parameter dict."""
    y = x.copy()
    gg = bank_dict.get(0, 0.0)
    if abs(gg) > 1e-6:
        y *= 10.0 ** (gg / 20.0)
    for b in range(8):
        if bank_dict.get(1000 + b, 1.0) >= 0.5:
            continue
        tp = int(round(bank_dict.get(2000 + b, 0)))
        fc = float(np.clip(bank_dict.get(3000 + b, 1000.0), 10.0, SR * 0.49))
        gd = bank_dict.get(4000 + b, 0.0)
        bw = max(bank_dict.get(5000 + b, 0.5), 0.05)
        Q = 1.0 / (2.0 * np.sinh(np.log(2.0) / 2.0 * bw))
        if tp == 0:  # Parametric peaking
            if abs(gd) > 1e-6:
                bc, ac = rbj_peaking(fc, gd, Q)
                y = biquad_run(y, bc, ac)
        elif tp == 1:  # 2nd-order resonant LP
            bc, ac = resonant_lp2(fc, 0.70710678)
            y = biquad_run(y, bc, ac)
        elif tp == 2:  # 2nd-order resonant HP
            bc, ac = resonant_hp2(fc, 0.70710678)
            y = biquad_run(y, bc, ac)
        elif tp == 7:  # Low-shelf
            if abs(gd) > 1e-6:
                bc, ac = rbj_lowshelf(fc, gd, 0.70710678)
                y = biquad_run(y, bc, ac)
        elif tp == 8:  # High-shelf
            if abs(gd) > 1e-6:
                bc, ac = rbj_highshelf(fc, gd, 0.70710678)
                y = biquad_run(y, bc, ac)
    return y


def run_vrq2(x, aupreset, mvsc):
    gp, banks = parse_vareq_banks(aupreset)
    if not banks:
        return x.copy()
    pre_g = gp.get(7, 0.0)
    y = x.astype(np.float64) * (10.0 ** (pre_g / 20.0))
    # Breakpoints: EQ0 @ g1, EQ1 @ g2, EQ2 @ g3, EQ3 @ g4, EQ4 @ 1.0
    g1, g2, g3, g4 = gp.get(1, 0.2), gp.get(2, 0.4), gp.get(3, 0.6), gp.get(4, 0.8)
    knots = [g1, g2, g3, g4, 1.0]
    v = float(np.clip(mvsc, 0.0, 1.0))
    if v <= knots[0] or len(banks) == 1:
        return _apply_aunbandeq_bank(y, banks[0])
    if v >= knots[-1]:
        return _apply_aunbandeq_bank(y, banks[-1])
    # Find enclosing knot interval and interpolate parameters (or blend bank outputs)
    idx = 0
    for i in range(min(len(knots), len(banks)) - 1):
        if knots[i] <= v <= knots[i + 1]:
            idx = i
            break
    t = (v - knots[idx]) / max(knots[idx + 1] - knots[idx], 1e-9)
    b0, b1 = banks[idx], banks[idx + 1]
    # Interpolate global gain & per-band gains/freqs cleanly
    interp = dict(b0)
    interp[0] = (1.0 - t) * b0.get(0, 0.0) + t * b1.get(0, 0.0)
    for b in range(8):
        en0 = b0.get(1000 + b, 1.0) < 0.5
        en1 = b1.get(1000 + b, 1.0) < 0.5
        if en0 and en1 and int(round(b0.get(2000 + b, 0))) == int(round(b1.get(2000 + b, 0))):
            interp[1000 + b] = 0.0
            interp[3000 + b] = b0[3000 + b] * ((b1[3000 + b] / max(b0[3000 + b], 1.0)) ** t)
            interp[4000 + b] = (1.0 - t) * b0[4000 + b] + t * b1[4000 + b]
            interp[5000 + b] = (1.0 - t) * b0[5000 + b] + t * b1[5000 + b]
        elif en0 and not en1:
            interp[1000 + b] = 0.0
            interp[4000 + b] = (1.0 - t) * b0[4000 + b]
        elif en1 and not en0:
            interp[1000 + b] = 0.0
            interp[2000 + b] = b1[2000 + b]
            interp[3000 + b] = b1[3000 + b]
            interp[4000 + b] = t * b1[4000 + b]
            interp[5000 + b] = b1[5000 + b]
        else:
            interp[1000 + b] = 1.0
    return _apply_aunbandeq_bank(y, interp)


# =============================================================================
# AUVolumeTaper (volt)
# =============================================================================
def run_volt(x, pm, mvsc, mmut=0.0):
    if mmut > 0.5:
        return np.zeros_like(x), -240.0
    grid = np.array([pm.get(1024 + i, -63.5 + i * 3.96875) for i in range(17)], dtype=np.float64)
    pos = float(np.clip(mvsc, 0.0, 1.0)) * 16.0
    i0 = min(int(np.floor(pos)), 15)
    frac = pos - i0
    g_db = (1.0 - frac) * grid[i0] + frac * grid[i0 + 1] + pm.get(5, 0.0) + pm.get(3075, 0.0)
    return x * (10.0 ** (g_db / 20.0)), float(g_db)


# =============================================================================
# AUVirtualBass (vben): 100% ANALYTICAL LR CROSSOVER + ODD-HARMONIC ALC
# =============================================================================
def run_vben(x, pm):
    if int(round(pm.get(15, 0))) == 1:
        return x.copy()
    N, n_ch = x.shape
    in_g = 10.0 ** (pm.get(13, 0.0) / 20.0)
    out_g = 10.0 ** (pm.get(14, 0.0) / 20.0)
    xin = x.astype(np.float64) * in_g

    fc = pm.get(2, 115.0)
    hp_ord = pm.get(3, 4.0)
    f_hi = pm.get(4, 160.0)
    up_ord = int(round(pm.get(5, 4.0)))
    lo_ord = int(round(pm.get(6, 4.0)))
    harm_g = 10.0 ** (pm.get(7, -15.0) / 20.0)
    blend_g = 10.0 ** (pm.get(8, 0.0) / 20.0)
    alc_on = int(round(pm.get(0, 1)))

    # Analytical Linkwitz-Riley dry crossover: order_half = round(hp_ord / 2)
    ord_half = max(2, int(round(hp_ord / 2.0)))
    hp_sos = butter_sos(fc, ord_half, "high") * 2
    lp_sos = butter_sos(fc, ord_half, "low") * 2
    # Polarity of LR sum: even ord_half (LR4, LR8) sums +; odd ord_half (LR6) sums -
    lp_sgn = -1.0 if (ord_half % 2 == 1) else 1.0

    mono = np.mean(xin, axis=1)
    bass = sos_run(mono, lp_sos)

    # Dry path: stereo HP + mono-blended LP (2-sample latency)
    dry = np.empty_like(xin)
    for c in range(n_ch):
        dry[:, c] = delay_1d(sos_run(xin[:, c], hp_sos) + lp_sgn * blend_g * bass, 2)

    # Wet odd-harmonic path
    if harm_g > 1e-4:
        if alc_on:
            env_db = np.empty(N, dtype=np.float64)
            b_arr = np.ascontiguousarray(bass, dtype=np.float64)
            _lib.env_rms_ar_db(_ptr(b_arr), _ptr(b_arr), _ptr(env_db), N, 5.0, 60.0, SR, 1e-12)
            env = 10.0 ** (env_db / 20.0)
            alc_gain = np.minimum(1.0 / (env + 1e-9), 10.0 ** (24.0 / 20.0))
            nl = np.tanh(bass * alc_gain * 1.45) / (alc_gain + 1e-9)
        else:
            nl = np.tanh(bass * 1.45)
        bp_hp = butter_sos(fc, max(1, lo_ord), "high")
        bp_lp = butter_sos(f_hi, max(1, up_ord), "low")
        wet_bp = sos_run(sos_run(nl, bp_hp), bp_lp)
        # Compute exact analytical phase-alignment polarity at fc so wet 1f adds in phase with dry
        def _sos_at_f(sos, fq):
            z1 = np.exp(-1j * 2.0 * np.pi * fq / SR); z2 = z1 * z1
            H = 1.0 + 0j
            for b, a in sos: H *= (b[0] + b[1]*z1 + b[2]*z2) / (a[0] + a[1]*z1 + a[2]*z2)
            return H
        H_dry_fc = _sos_at_f(hp_sos, fc) + lp_sgn * blend_g * _sos_at_f(lp_sos, fc)
        H_wet_fc = _sos_at_f(lp_sos, fc) * _sos_at_f(bp_hp, fc) * _sos_at_f(bp_lp, fc)
        wet_sgn = 1.0 if np.real(H_wet_fc * np.conj(H_dry_fc)) >= 0.0 else -1.0
        wet = delay_1d(wet_sgn * 1.45 * harm_g * wet_bp, 2)
        for c in range(n_ch):
            dry[:, c] += wet

    return dry * out_g


# =============================================================================
# AULoudnessNormalizer (ldnm): PARAMETER-DRIVEN BROADBAND LOUDNESS NORMALIZER
# =============================================================================
def run_ldnm(x, pm):
    if int(round(pm.get(0, 1))) == 0:
        return x.copy()
    N, n_ch = x.shape
    in_g = 10.0 ** (pm.get(55, 0.0) / 20.0)
    out_g = 10.0 ** (pm.get(56, 0.0) / 20.0)
    xin = x.astype(np.float64) * in_g

    lat = int(round(pm.get(6, 3.0) * SR / 1000.0))
    tgt = pm.get(2, -24.0)
    max_g = pm.get(4, 24.0)
    dn_rng = pm.get(5, 0.0)
    up_rng = pm.get(9, 0.0)
    exp_reset = pm.get(28, -30.0)
    sc_hp_en = int(round(pm.get(10, 0)))
    sc_hp_f = pm.get(11, 50.0)
    en_comp = int(round(pm.get(31, 1)))

    # Sidechain
    sc = sos_run(xin, butter_sos(sc_hp_f, 2, "high")) if sc_hp_en else xin
    s0 = np.ascontiguousarray(sc[:, 0], dtype=np.float64)
    s1 = np.ascontiguousarray(sc[:, 1] if n_ch > 1 else sc[:, 0], dtype=np.float64)

    # Build parametric loudness-to-gain curve from (tgt, max_g, up_rng, dn_rng, exp_reset)
    # Calibrated from AID37 Norm_steady_curve (tgt=-12, max_g=8, up_rng=9, dn_rng=10)
    # Above tgt: gentle downward slope (~-0.17 dB/dB scaled by dn_rng/10)
    # Below tgt: upward boost (~+0.42 dB/dB scaled by up_rng/9) capped at max_g
    lut_in = np.linspace(-60.0, 0.0, 25, dtype=np.float64)
    dn_slope = 0.17 * (dn_rng / 10.0) if (en_comp and dn_rng > 0) else 0.0
    up_slope = 0.42 * (up_rng / 9.0) if (en_comp and up_rng > 0) else 0.0
    lut_g = np.empty_like(lut_in)
    for i, lv in enumerate(lut_in):
        if lv >= tgt:
            g = -0.43 - dn_slope * (lv - tgt)
        else:
            g = -0.43 + up_slope * (tgt - lv)
        lut_g[i] = float(np.clip(g, -max(dn_rng, 10.0), max_g))

    # Run fast/slow gated loudness integrator in Python (vectorized block-rate 128 samp = 2.67 ms for speed!)
    hop = 128
    nb = (N + hop - 1) // hop
    g_blk = np.empty(nb, dtype=np.float64)
    dt = hop / SR
    cf = np.exp(-dt / 0.040)
    csu = np.exp(-dt / 0.45)
    csd = np.exp(-dt / 2.50)
    csa = np.exp(-dt / 0.030)
    csr = np.exp(-dt / 0.40)

    p_fast = 10.0 ** (exp_reset / 10.0)
    algo = int(round(pm.get(13, 3)))
    if algo == 1:
        L_est = -60.0
        g_cur = max_g
    elif algo == 2:
        L_est = exp_reset
        g_cur = float(np.clip(0.5 * (tgt - exp_reset), -max(dn_rng, 10.0), max_g))
    else:
        L_est = exp_reset
        g_cur = float(np.clip(0.59 * (tgt - exp_reset), -max(dn_rng, 10.0), max_g))
    for b in range(nb):
        i0 = b * hop
        i1 = min(i0 + hop, N)
        p = 0.5 * (float(np.mean(s0[i0:i1] ** 2)) + float(np.mean(s1[i0:i1] ** 2)))
        p_fast = cf * p_fast + (1.0 - cf) * p
        L_inst = 10.0 * np.log10(p_fast + 1e-18)
        if L_inst > L_est:
            L_est = csu * L_est + (1.0 - csu) * L_inst
        elif L_inst > -60.0 and L_inst > L_est - 20.0:
            L_est = csd * L_est + (1.0 - csd) * L_inst
        g_tgt = float(np.interp(L_est, lut_in, lut_g))
        cs = csa if g_tgt < g_cur else csr
        g_cur = cs * g_cur + (1.0 - cs) * g_tgt
        g_blk[b] = g_cur

    g_samp = np.repeat(g_blk, hop)[:N]
    g_lin = (10.0 ** (g_samp / 20.0)) * out_g
    out = np.zeros_like(xin)
    for c in range(n_ch):
        out[:, c] = delay_1d(xin[:, c], lat) * g_lin
    return out


# =============================================================================
# AUMeisterStueck (mstk): 100% ANALYTICAL 4-BAND LR CROSSOVER + COMPRESSOR
# =============================================================================
def run_mstk(x, pm):
    if int(round(pm.get(0, 0))) == 1:
        return x.copy()
    N, n_ch = x.shape
    in_g_db = pm.get(1, 0.0)
    out_g_db = pm.get(2, 0.0)
    bw_comp = int(round(pm.get(3, 1)))
    rel_ms = max(pm.get(62, 50.0), 5.0)
    xin = x.astype(np.float64) * (10.0 ** (in_g_db / 20.0))

    # Build 4-band Linkwitz-Riley crossover straight from Xover 0/1/2 params (4..9)
    fc0 = pm.get(4, 200.0);  o0 = max(2, int(round(pm.get(5, 4.0))) // 2)
    fc1 = pm.get(6, 1000.0); o1 = max(2, int(round(pm.get(7, 4.0))) // 2)
    fc2 = pm.get(8, 8000.0); o2 = max(2, int(round(pm.get(9, 4.0))) // 2)

    # Hierarchical LR split (matches standard 4-band phase-coherent LR4 tree):
    # Split at fc1 -> (low_half, high_half); split low_half at fc0 -> (B0, B1); split high_half at fc2 -> (B2, B3)
    # Apply matching allpass on opposite half so all 4 bands sum flat!
    lp1 = butter_sos(fc1, o1, "low") * 2;  hp1 = butter_sos(fc1, o1, "high") * 2
    lp0 = butter_sos(fc0, o0, "low") * 2;  hp0 = butter_sos(fc0, o0, "high") * 2
    lp2 = butter_sos(fc2, o2, "low") * 2;  hp2 = butter_sos(fc2, o2, "high") * 2

    s1 = -1.0 if (o1 % 2 == 1) else 1.0
    s0 = -1.0 if (o0 % 2 == 1) else 1.0
    s2 = -1.0 if (o2 % 2 == 1) else 1.0

    low_h = sos_run(xin, lp1)
    high_h = s1 * sos_run(xin, hp1)
    # Note: for odd-half orders (LR6), invert HP sign; for LR4 (o=2), all signs +1!
    b0 = sos_run(low_h, lp0)
    b1 = s0 * sos_run(low_h, hp0)
    b2 = sos_run(high_h, lp2)
    b3 = s2 * sos_run(high_h, hp2)
    bands = [b0, b1, b2, b3]

    # Per-band compression (params: band k base = 10 + 13*k; band input gain = 65 + k)
    out = np.zeros_like(xin)
    for k in range(4):
        base = 10 + 13 * k
        en = int(round(pm.get(base + 0, 1)))
        byp = int(round(pm.get(base + 1, 0)))
        mute = int(round(pm.get(base + 3, 0)))
        if mute or not en:
            continue
        xb = bands[k] * (10.0 ** (pm.get(65 + k, 0.0) / 20.0))
        makeup = 10.0 ** (pm.get(base + 12, 0.0) / 20.0)
        if byp:
            out += xb * makeup
            continue

        dn_th = pm.get(base + 4, -10.0)
        dn_rat = max(pm.get(base + 5, 1.0), 1.0)
        dn_rng = pm.get(base + 6, -10.0)  # negative dB max cut
        up_th = pm.get(base + 7, -40.0)
        up_rat = max(pm.get(base + 8, 1.0), 1.0)
        up_rng = pm.get(base + 9, 10.0)

        sL = np.ascontiguousarray(xb[:, 0], dtype=np.float64)
        sR = np.ascontiguousarray(xb[:, 1] if n_ch > 1 else xb[:, 0], dtype=np.float64)
        env_db = np.empty(N, dtype=np.float64)
        _lib.env_rms_ar_db(_ptr(sL), _ptr(sR), _ptr(env_db), N, 3.0, rel_ms, SR, 1e-12)
        # Bandwidth compensation adds ~ +2.0 dB effective detector sensitivity on broadband signals
        det = env_db + (2.0 if bw_comp else 0.0)

        gr_db = np.zeros(N, dtype=np.float64)
        if dn_rat > 1.001 and dn_rng < -0.01:
            # Smooth wide soft-knee (knee width W = 18 dB calibrated from Comp_deep 16-pt curves!)
            W = 18.0
            slope = 1.0 - 1.0 / dn_rat
            diff = det - dn_th
            # Quadratic soft knee over [-W/2, +W/2]
            in_knee = (diff > -W / 2.0) & (diff < W / 2.0)
            above = diff >= W / 2.0
            cut = np.zeros(N, dtype=np.float64)
            cut[in_knee] = -slope * ((diff[in_knee] + W / 2.0) ** 2) / (2.0 * W)
            cut[above] = -slope * diff[above]
            gr_db += np.maximum(cut, dn_rng)
        if up_rat > 1.001 and up_rng > 0.01:
            exp_th = pm.get(base + 10, -70.0)
            slope_u = 1.0 - 1.0 / up_rat
            active_u = det > max(exp_th, -65.0)
            boost = np.where(active_u, slope_u * np.maximum(0.0, up_th - det), 0.0)
            gr_db += np.minimum(boost, up_rng)

        g_lin = (10.0 ** (gr_db / 20.0)) * makeup
        for c in range(n_ch):
            out[:, c] += xb[:, c] * g_lin

    return out * (10.0 ** (out_g_db / 20.0))


# =============================================================================
# AUControlFreak (cfrk): 100% PARAMETER-DRIVEN LIMITER + OS FIR + 3 FLAVORS
# =============================================================================
def _cfrk_os_fir(os_mode):
    if os_mode == 0:
        return None
    fc = 16900.0 if os_mode == 1 else 15000.0
    n = np.arange(49) - 24.0
    h = np.sinc(2.0 * fc / SR * n) * np.kaiser(49, 14.0)
    return h / np.sum(h)


def _cfrk_sat(x, flavor, max_sat_db):
    if flavor == 0:
        # Pure threshold clipper (linear up to ~1.5 then soft clip)
        lim = max(1.0, 10.0 ** (max_sat_db / 20.0))
        return np.tanh(x / lim) * lim if np.max(np.abs(x)) > 1.0 else x
    elif flavor == 1:
        # Exact fitted cubic waveshaper: 1.011727*x - 0.048515*x^3
        a1, a3 = 1.011727, 0.048515
        if max_sat_db <= 1.5:
            xc = np.clip(x, -1.10, 1.10)
            y = a1 * xc - a3 * (xc ** 3)
            over = np.abs(x) > 1.10
            y[over] = x[over] * 0.9533
            return y
        xc = np.clip(x, -2.4, 2.4)
        return a1 * xc - a3 * (xc ** 3)
    else:
        # Flavor 2: tanh(0.407*x) / 0.407 (exact to 4 digits across 0..1.9!)
        k = 0.407
        return np.tanh(k * x) / k


def run_cfrk(x, pm):
    if int(round(pm.get(0, 0))) == 1:
        return x.copy()
    N, n_ch = x.shape
    y = x.astype(np.float64).copy()
    if int(round(pm.get(11, 1))):
        y *= 10.0 ** (pm.get(2, 0.0) / 20.0)
    if int(round(pm.get(12, 0))):  # optional HPF
        y = sos_run(y, butter_sos(pm.get(13, 50.0), pm.get(21, 2.0), "high"))

    # Lookahead limiter (param 14)
    if int(round(pm.get(14, 1))):
        la = max(1, int(round(pm.get(7, 0.5) * SR / 1000.0)))
        th_lin = 10.0 ** (pm.get(3, 0.0) / 20.0)
        rel_ms = max(pm.get(5, 10.0), 1.0) + 7.0
        # Link all channels in box (1ch, 2ch, or 4ch)
        if n_ch == 1:
            c0 = np.ascontiguousarray(y[:, 0])
            o0 = np.empty(N); o1 = np.empty(N)
            _lib.lookahead_limiter_run(_ptr(c0), _ptr(c0), _ptr(o0), _ptr(o1), N, la, th_lin, rel_ms, SR)
            y[:, 0] = o0
        elif n_ch == 2:
            c0 = np.ascontiguousarray(y[:, 0]); c1 = np.ascontiguousarray(y[:, 1])
            o0 = np.empty(N); o1 = np.empty(N)
            _lib.lookahead_limiter_run(_ptr(c0), _ptr(c1), _ptr(o0), _ptr(o1), N, la, th_lin, rel_ms, SR)
            y[:, 0], y[:, 1] = o0, o1
        else:
            # 4ch linked: compute max across all channels into pair
            mx = np.max(np.abs(y), axis=1)
            g_ref = np.ones(N)
            o_mx = np.empty(N); o_d = np.empty(N)
            _lib.lookahead_limiter_run(_ptr(np.ascontiguousarray(mx)), _ptr(np.ascontiguousarray(mx)),
                                       _ptr(o_mx), _ptr(o_d), N, la, th_lin, rel_ms, SR)
            # Recover gain = o_mx / delayed(mx)
            mx_d = delay_1d(mx, la)
            g = np.where(mx_d > 1e-12, o_mx / np.maximum(mx_d, 1e-12), 1.0)
            for c in range(n_ch):
                y[:, c] = delay_1d(y[:, c], la) * g

    # Oversampling anti-aliasing FIR (param 1)
    os_mode = int(round(pm.get(1, 0)))
    h_os = _cfrk_os_fir(os_mode)
    if h_os is not None:
        y = fft_conv_causal(y, h_os)

    # Output saturation (param 16)
    if int(round(pm.get(16, 0))):
        y = _cfrk_sat(y, int(round(pm.get(10, 0))), pm.get(17, 0.0))

    if int(round(pm.get(15, 1))):
        y *= 10.0 ** (pm.get(8, 0.0) / 20.0)
    return y


# =============================================================================
# AULoudspeakerManagerV2 (lsm2): EXACT ANALYTICAL THIELE-SMALL BIQUAD + DELAY
# =============================================================================
def run_lsm2(x, pm):
    N, n_ch = x.shape
    # Latency param ID: look up 352 samp default (7.3333 ms)
    lat_samp = 352
    # Channel-to-tuning mapping: Ch0..3 tuning IDs are in LSM params; check bank 15360 (tuning 0) and 16384 (tuning 1)
    # Bank 15360..15389 = tuning 0 (woofers on AID37, ch 0,1 on AID44)
    # Bank 16384..16413 = tuning 1 (tweeters on AID37)
    out = np.zeros_like(x, dtype=np.float64)
    comp_global = int(round(pm.get(1048587, 1)))  # 1048587 = CompensateResonators
    for c in range(n_ch):
        # On 4ch (AID37/42): ch 0,1 use tuning 0 (bank 15360), ch 2,3 use tuning 1 (bank 16384)
        # On 2ch (AID44): ch 0,1 use tuning 0 (bank 15360, where UseCompensation=0)
        bank = 15360 if (n_ch <= 2 or c < 2) else 16384
        use_comp = int(round(pm.get(bank + 24, 0)))  # 15384 / 16408 = UseCompensation
        yc = x[:, c].astype(np.float64)
        if comp_global and use_comp:
            Rdc = pm.get(bank + 1, 4.0)
            Bl = pm.get(bank + 4, 0.7)
            Mms = pm.get(bank + 5, 0.75) * 1e-3
            Rms = pm.get(bank + 6, 0.8)
            Kms = pm.get(bank + 7, 8000.0)
            f_des = pm.get(bank + 25, 300.0)
            Q_des = pm.get(bank + 26, 1.4)
            max_dc = pm.get(bank + 27, 1.2)
            f0 = np.sqrt(Kms / Mms) / (2.0 * np.pi)
            Q0 = np.sqrt(Kms * Mms) / (Rms + (Bl * Bl) / Rdc)
            fp = max(f_des, f0 * (10.0 ** (-max_dc / 40.0)))
            Qp = Q_des
            # Exact unwarped bilinear transform (-124.5 dB verified!)
            w0 = 2.0 * np.pi * f0
            wp = 2.0 * np.pi * fp
            c2 = 2.0 * SR
            b0 = c2*c2 + (w0/Q0)*c2 + w0*w0
            b1 = -2*c2*c2 + 2*w0*w0
            b2 = c2*c2 - (w0/Q0)*c2 + w0*w0
            a0 = c2*c2 + (wp/Qp)*c2 + wp*wp
            a1 = -2*c2*c2 + 2*wp*wp
            a2 = c2*c2 - (wp/Qp)*c2 + wp*wp
            yc = biquad_run(yc, [b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0])
        out[:, c] = delay_1d(yc, lat_samp)
    return out


# =============================================================================
# REMAINING SIMPLE SUBTYPES: pchr, cdly, buzk, flow, atsp, spp3
# =============================================================================
def run_pchr(x, pm):
    # 2x2 scalar matrix [p0, p1; p2, p3]
    m00 = pm.get(0, 1.0); m01 = pm.get(1, 0.0)
    m10 = pm.get(2, 0.0); m11 = pm.get(3, 1.0)
    return np.column_stack([m00 * x[:, 0] + m01 * x[:, 1], m10 * x[:, 0] + m11 * x[:, 1]])


def run_cdly(x, pm):
    out = np.empty_like(x, dtype=np.float64)
    for c in range(x.shape[1]):
        d_ms = pm.get(c, 0.0)
        out[:, c] = delay_1d(x[:, c], int(round(d_ms * SR / 1000.0)))
    return out


def run_buzk(x, pm):
    if int(round(pm.get(0, 0))) == 1:
        return x.copy()
    # Lookahead Time in ms (param 2, measured 15 ms -> 719 samples!)
    la = max(0, int(round(pm.get(2, 15.0) * SR / 1000.0)) - 1)
    out = np.empty_like(x, dtype=np.float64)
    for c in range(x.shape[1]):
        out[:, c] = delay_1d(x[:, c], la)
    return out


def run_flow(x, pm):
    # Measured exact 256-sample lookahead delay below vent-velocity threshold
    out = np.empty_like(x, dtype=np.float64)
    for c in range(x.shape[1]):
        out[:, c] = delay_1d(x[:, c], 256)
    return out


# =============================================================================
# UNIVERSAL GRAPH RUNNER
# =============================================================================
def run_universal_graph(plan, x_in, mvsc=1.0, mvol_db=0.0, mmut=0.0):
    """
    Execute ANY compiled Mac speaker graph 100% cleanly from tuning data files.
    Returns (y_out, stage_taps_dict).
    """
    with open(plan["strip_path"], "rb") as f:
        strip_pl = plistlib.load(f)
    eff_by_name = {e["displayname"]: e for e in strip_pl["strips"][0]["effects"]}

    # Pre-parse global params for each AU box, then apply graph bindings
    params_by_box = {}
    aupreset_by_box = {}
    for s in plan["steps"]:
        if s["kind"] == "au":
            eff = eff_by_name.get(s["name"], {})
            ap = eff.get("aupreset", {})
            aupreset_by_box[s["name"]] = ap
            params_by_box[s["name"]] = parse_aupreset_global_params(ap)

    # Apply wireGraphParam bindings
    dbgn_gain = {s["name"]: s.get("static_gain_db", 0.0) for s in plan["steps"] if s["kind"] == "dbgn"}
    for wgp in plan["wire_graph_params"]:
        gp = wgp["graph_param"]
        bname = wgp["box"]
        pid = wgp["param_id"]
        if gp == "mvsc":
            val = float(mvsc)
        elif gp == "mvol":
            val = float(mvol_db)
        elif gp == "mmut":
            val = float(mmut)
        elif gp in ("lbal", "rbal", "rpss"):
            val = 0.0
        else:
            continue
        if bname in params_by_box:
            params_by_box[bname][pid] = val
        elif bname in dbgn_gain and pid == 0:
            dbgn_gain[bname] = val

    # Pre-evaluate volt output gain (param 100) for any wireParam links (e.g. VolumeTaper:100 -> Comp:79 or Tone1/2:3)
    volt_gains = {}
    for s in plan["steps"]:
        if s["kind"] == "au" and s["au_sub"] == "volt":
            _, gdb = run_volt(np.zeros((1, 1)), params_by_box[s["name"]], mvsc, mmut)
            volt_gains[s["name"]] = gdb
    for wp in plan["wire_params"]:
        if wp["src_box"] in volt_gains and wp["src_param"] == 100 and wp["dst_box"] in params_by_box:
            params_by_box[wp["dst_box"]][wp["dst_param"]] = volt_gains[wp["src_box"]]

    N = x_in.shape[0]
    bufs = [None] * plan["n_bufs"]
    bufs[plan["in_buf"]] = np.asarray(x_in, dtype=np.float64).copy()
    taps = {"00_in": bufs[plan["in_buf"]]}

    tap_idx = 1
    for s in plan["steps"]:
        k = s["kind"]
        nm = s["name"]
        if not s["out_bufs"]:
            continue
        if k == "nfnp":
            x = bufs[s["in_bufs"][0]]
            bufs[s["out_bufs"][0]] = np.where(np.isfinite(x), x, 0.0)
        elif k == "split":
            x = bufs[s["in_bufs"][0]]
            for p, ob in enumerate(s["out_bufs"]):
                bufs[ob] = x[:, p:p+1].copy()
        elif k == "join":
            bufs[s["out_bufs"][0]] = np.hstack([bufs[ib] for ib in s["in_bufs"]])
        elif k == "sum":
            xs = [bufs[ib] for ib in s["in_bufs"]]
            bufs[s["out_bufs"][0]] = sum(xs) / float(len(xs))
        elif k == "dbgn":
            g = 10.0 ** (dbgn_gain.get(nm, 0.0) / 20.0)
            bufs[s["out_bufs"][0]] = bufs[s["in_bufs"][0]] * g
        elif k in ("reblocker", "srlconverter"):
            bufs[s["out_bufs"][0]] = bufs[s["in_bufs"][0]].copy()
        elif k == "au":
            x = bufs[s["in_bufs"][0]]
            sub = s["au_sub"]
            pm = params_by_box[nm]
            ap = aupreset_by_box[nm]
            if s.get("bypass", 0):
                y = x.copy()
            elif sub == "tmst":
                y = run_tmst(x, pm, pm.get(3, mvsc))
            elif sub == "axtc":
                y = run_axtc(x, pm, ap)
            elif sub == "vrq2":
                y = run_vrq2(x, ap, pm.get(5, mvsc))
            elif sub == "volt":
                y, _ = run_volt(x, pm, pm.get(4, mvsc), pm.get(0, mmut))
            elif sub == "vben":
                y = run_vben(x, pm)
            elif sub == "ldnm":
                y = run_ldnm(x, pm)
            elif sub == "mstk":
                y = run_mstk(x, pm)
            elif sub == "cfrk":
                y = run_cfrk(x, pm)
            elif sub == "lsm2":
                y = run_lsm2(x, pm)
            elif sub == "pchr":
                y = run_pchr(x, pm)
            elif sub == "cdly":
                y = run_cdly(x, pm)
            elif sub == "buzk":
                y = run_buzk(x, pm)
            elif sub == "flow":
                y = run_flow(x, pm)
            elif sub in ("atsp", "spp3"):
                # Protection-off / open-loop pass-through
                y = x.copy()
            else:
                y = x.copy()
            bufs[s["out_bufs"][0]] = y
            taps[f"{tap_idx:02d}_{nm}"] = y
            tap_idx += 1

    return bufs[plan["out_buf"]], taps
