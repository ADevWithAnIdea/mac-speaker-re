"""Final Comprehensive Verification Suite for Stage 10b_LSM_Pdef Case B (MaskingDetector) & Case C (Thermal).

Compares OLD baseline (stage10b_lsm_pdef.c) vs NEW clean-room analytical prototype
(probes/probe_lsm_mask_close.c + c_le = min(1.0*(fs*le/rdc)^2, 0.45)) across:
  1) Exact 1e-6 dB E_mask RMSE on speech_v100, music_synth_v100, system_sounds_v100 (40 real chunks)
  2) ALL 7 Case B real tracks (speech, music_synth, system_sounds at v100 & v050 + stepped_pink 0 ULP)
  3) Case C sweep_m6_v100_Pdef (TempOnly + Full Pdef)
  4) Case C synthetic thermal suite (tweeter soft+hard+cooldown across amp, freq, T_soft, T_hard, SlowRelease + woofer hard cut)
"""

from __future__ import annotations

import array
import ctypes
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import oracle
from mac_primitives import as_f32_ptr
from stages.stage10b_lsm_pdef import Stage10bLSMPdef, _LsmPdefConfigC, _build_admittance_iir

FS = 48000.0
PROBE_SO = ROOT / "probes" / "libprobe_lsm_mask.dylib"
P0 = 1034 * 1024; P2 = 1036 * 1024
PROBE_AMP = 1.20


def build_tweeter_y_cle1(params, spkr_type, cle_mult=1.0):
    tmod = 6144 + spkr_type * 1024
    rdc = params[tmod+1]["val"]; bl = params[tmod+4]["val"]; mms = params[tmod+5]["val"] * 1e-3
    rms = params[tmod+6]["val"]; kms = params[tmod+7]["val"]
    en_lr2 = params[tmod+13]["val"] > 0.5
    rle2 = params[tmod+15]["val"]; le = params[tmod+16]["val"]; le2 = params[tmod+17]["val"]
    stiff_le = en_lr2 and le > 1e-9 and (rdc / (le * FS) >= 3.0)
    if not stiff_le:
        return _build_admittance_iir(rdc, bl, params[tmod+5]["val"], rms, kms, en_lr2, rle2, le, le2, FS)
    def pmul(p, q):
        r = [0.0] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q): r[i + j] += a * b
        return r
    def padd(p, q):
        return [(p[i] if i < len(p) else 0.0) + (q[i] if i < len(q) else 0.0) for i in range(max(len(p), len(q)))]
    def ppow(base, e):
        r = [1.0]
        for _ in range(e): r = pmul(r, base)
        return r
    Dm = [kms, rms, mms]; Nm = [0.0, bl * bl]
    De = [rle2, le2]; Ne = [rdc * rle2, rdc * le2 + rle2 * le2]
    num_s = pmul(De, Dm); den_s = padd(pmul(Ne, Dm), pmul(Nm, De))
    deg = max(len(num_s), len(den_s)) - 1
    while len(num_s) <= deg: num_s.append(0.0)
    while len(den_s) <= deg: den_s.append(0.0)
    c = 2.0 * FS; bz = [0.0] * (deg + 1); az = [0.0] * (deg + 1)
    for k in range(deg + 1):
        term = pmul(ppow([1.0, -1.0], k), ppow([1.0, 1.0], deg - k))
        ck = c ** k
        for i, v in enumerate(term):
            bz[i] += num_s[k] * ck * v; az[i] += den_s[k] * ck * v
    a0 = az[0]
    bz = [v / a0 for v in bz]; az = [v / a0 for v in az]
    c_le = min(cle_mult * (FS * le / max(rdc, 1e-6)) ** 2, 0.45)
    bz = pmul(bz, [1.0 - c_le, c_le])
    while len(bz) < 5: bz.append(0.0)
    while len(az) < 5: az.append(0.0)
    return tuple(bz[:5]), tuple(az[:5])


def apply_cle1(st, params):
    for c in range(4):
        spkr_type = int(round(params[21504 + c]["val"]))
        if spkr_type == 1:
            yb, ya = build_tweeter_y_cle1(params, spkr_type, cle_mult=1.0)
            for k in range(5):
                st.cfg_c.ch[c].therm_y_b[k] = yb[k]
                st.cfg_c.ch[c].therm_y_a[k] = ya[k]


def run_new(lib, params, buf, overrides=None, trace=False):
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=overrides)
    apply_cle1(st, params)
    p = lib.lsm_pdef_create(ctypes.byref(st.cfg_c))
    n_fr = len(buf) // 4
    n_blk = n_fr // 256
    if trace:
        v2 = (ctypes.c_double * n_blk)(); h2 = (ctypes.c_double * n_blk)(); e2 = (ctypes.c_double * n_blk)()
        v3 = (ctypes.c_double * n_blk)(); h3 = (ctypes.c_double * n_blk)(); e3 = (ctypes.c_double * n_blk)()
        em = (ctypes.c_double * n_blk)()
        lib.lsm_pdef_set_trace(p, v2, h2, e2, v3, h3, e3, em, n_blk)
    om = array.array("f", [0.0]) * len(buf)
    lib.lsm_pdef_process_interleaved(p, as_f32_ptr(buf), 4, as_f32_ptr(om), n_fr, 512)
    lib.lsm_pdef_destroy(p)
    if trace:
        return om, list(em)
    return om


def run_old(params, buf, overrides=None):
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=overrides)
    return st.process_interleaved(buf, in_ch=4, block_size=512)


def bsearch_emask_clean(tw2, target_chunk_k, lo, hi, tw3=None):
    n = len(tw2)
    buf = array.array("f", [0.0]) * (n * 4)
    w750 = 2.0 * math.pi * 750.0 / FS
    for i in range(n):
        buf[i * 4 + 2] = tw2[i]
        if tw3 is not None: buf[i * 4 + 3] = tw3[i]
    s0 = target_chunk_k * 256 - 160 if target_chunk_k >= 1 else 0
    i0 = target_chunk_k * 256 + 208 if target_chunk_k >= 1 else 368
    i1 = i0 + 48
    for i in range(s0, min(n, s0 + 96)):
        buf[i * 4 + 0] = PROBE_AMP * math.sin(w750 * i)
    ov_base = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0),
        ("LSM", 1048577, 0.2),
        ("LSM", P0 + 9, 0.05), ("LSM", P0 + 10, 0.06), ("LSM", P0 + 11, 0.07),
        ("LSM", P0 + 22, 40.0),
    ]
    o_ref = oracle.run_box("LSM", buf, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off",
                           overrides=ov_base + [("LSM", P0+12, 190.0), ("LSM", P0+13, 195.0), ("LSM", P0+14, 200.0), ("LSM", P0+15, 200.0)])
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        o_m = oracle.run_box("LSM", buf, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off",
                             overrides=ov_base + [("LSM", P0+12, mid), ("LSM", P0+13, mid + 10.0), ("LSM", P0+14, mid + 20.0), ("LSM", P0+15, 200.0)])
        if max(abs(o_m[i * 4 + 0] - o_ref[i * 4 + 0]) for i in range(i0, i1)) > 1e-7:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def snr_ch(ref, pred):
    n = len(ref) // 4
    chs = []; ts = te = tm = 0.0
    for c in range(4):
        s = e = m = 0.0
        for i in range(n):
            r = ref[i * 4 + c]; d = r - pred[i * 4 + c]
            s += r * r; e += d * d
            if abs(d) > m: m = abs(d)
        ts += s; te += e
        if m > tm: tm = m
        chs.append(10.0 * math.log10(s / e) if e > 0 else float("inf"))
    return (10.0 * math.log10(ts / te) if te > 0 else float("inf")), tm, chs


def main():
    params = oracle.get_box_params("AID37_general", "LSM")
    lib = ctypes.CDLL(str(PROBE_SO))
    lib.lsm_pdef_create.argtypes = [ctypes.POINTER(_LsmPdefConfigC)]; lib.lsm_pdef_create.restype = ctypes.c_void_p
    lib.lsm_pdef_destroy.argtypes = [ctypes.c_void_p]; lib.lsm_pdef_destroy.restype = None
    lib.lsm_pdef_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
    lib.lsm_pdef_set_trace.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_double)] * 7 + [ctypes.c_size_t]

    print("=== 1. Case B: True 1e-6 dB E_mask RMSE across ALL 3 Real Tracks ===")
    for track, ks in [
        ("speech_v100_Pdef", [200, 400, 680, 690, 697, 700, 900, 1140, 1150, 1151, 1152, 1155, 1160, 1180, 1200]),
        ("music_synth_v100_Pdef", [200, 500, 695, 700, 703, 705, 710, 715, 720, 1475, 1480, 1481, 1485]),
        ("system_sounds_v100_Pdef", [50, 150, 300, 450, 600, 750, 886, 887, 888, 889, 890, 900]),
    ]:
        arr = oracle.read_f32(oracle.CAPTURES_DIR / track / "09_ControlFreak.f32")
        n_use = min(len(arr) // 4, (max(ks) + 6) * 256)
        buf_sub = arr[:n_use * 4]
        tw2 = [buf_sub[i * 4 + 2] for i in range(n_use)]
        tw3 = [buf_sub[i * 4 + 3] for i in range(n_use)]
        _, em = run_new(lib, params, buf_sub, overrides=[
            ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
            ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0),
        ], trace=True)
        sq = 0.0; mx = 0.0; wk = -1
        for kk in ks:
            eo = bsearch_emask_clean(tw2, kk, max(em[kk] - 2.0, -25.0), em[kk] + 2.0, tw3=tw3)
            d = eo - em[kk]; sq += d * d
            if abs(d) > abs(mx): mx = d; wk = kk
        print(f"  {track:25s} ({len(ks):2d} chunks): RMSE = {math.sqrt(sq/len(ks)):.6f} dB | max = {mx:+.6f} dB (k={wk})")

    print("\n=== 2. Case B: ALL 7 Real Tracks (OLD baseline vs NEW prototype) ===")
    for track in [
        "speech_v100_Pdef", "music_synth_v100_Pdef", "system_sounds_v100_Pdef",
        "speech_v050_Pdef", "music_synth_v050_Pdef", "system_sounds_v050_Pdef",
        "stepped_pink_v100_Pdef",
    ]:
        cap = oracle.CAPTURES_DIR / track
        x = oracle.read_f32(cap / "09_ControlFreak.f32")
        y_ref = oracle.read_f32(cap / "10_LSM.f32")
        y_old = run_old(params, x)
        y_new = run_new(lib, params, x)
        cmp_n = oracle.compare_f32(y_ref, y_new)
        t_o, m_o, c_o = snr_ch(y_ref, y_old)
        t_n, m_n, c_n = snr_ch(y_ref, y_new)
        if cmp_n["exact"]:
            print(f"  {track:25s}: OLD={t_o:6.2f} -> NEW=BYTE-EXACT (0 ULP!)")
        else:
            print(f"  {track:25s}: OLD={t_o:6.2f} dB (max {m_o:.2e}) -> NEW={t_n:6.2f} dB (c0={c_n[0]:5.2f}, c1={c_n[1]:5.2f}, max {m_n:.2e}) [{t_n-t_o:+6.2f} dB]")

    print("\n=== 3. Case C: sweep_m6_v100_Pdef (TempOnly & Full Pdef, OLD vs NEW) ===")
    x_sw = oracle.read_f32(oracle.CAPTURES_DIR / "sweep_m6_v100_Pdef" / "09_ControlFreak.f32")
    ov_to = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0)]
    y_to_ref = oracle.run_box("LSM", x_sw, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_to)
    y_to_old = run_old(params, x_sw, overrides=ov_to)
    y_to_new = run_new(lib, params, x_sw, overrides=ov_to)
    to_o, mo_o, co_o = snr_ch(y_to_ref, y_to_old)
    to_n, mo_n, co_n = snr_ch(y_to_ref, y_to_new)
    print(f"  sweep_m6 TempOnly : OLD={to_o:6.2f} dB (c0={co_o[0]:5.2f}, c2={co_o[2]:5.2f}, max {mo_o:.2e}) -> NEW={to_n:6.2f} dB (c0={co_n[0]:5.2f}, c2={co_n[2]:5.2f}, max {mo_n:.2e}) [{to_n-to_o:+5.2f} dB, c2 {co_n[2]-co_o[2]:+5.2f} dB]")

    y_fp_ref = oracle.read_f32(oracle.CAPTURES_DIR / "sweep_m6_v100_Pdef" / "10_LSM.f32")
    y_fp_old = run_old(params, x_sw)
    y_fp_new = run_new(lib, params, x_sw)
    fp_o, mf_o, cf_o = snr_ch(y_fp_ref, y_fp_old)
    fp_n, mf_n, cf_n = snr_ch(y_fp_ref, y_fp_new)
    print(f"  sweep_m6 Full Pdef: OLD={fp_o:6.2f} dB (c0={cf_o[0]:5.2f}, c2={cf_o[2]:5.2f}, max {mf_o:.2e}) -> NEW={fp_n:6.2f} dB (c0={cf_n[0]:5.2f}, c2={cf_n[2]:5.2f}, max {mf_n:.2e}) [{fp_n-fp_o:+5.2f} dB, c2 {cf_n[2]-cf_o[2]:+5.2f} dB]")

    print("\n=== 4. Case C: Synthetic Thermal Suite (OLD vs NEW, ControlTemperature=1, LinkSlowGains=1) ===")
    synth_cases = [
        ("Tw 6kHz amp=0.22 (soft+hard)", 2, 6000.0, 0.22, 340, None),
        ("Tw 6kHz amp=0.30 (fast hard)", 2, 6000.0, 0.30, 200, None),
        ("Tw 6kHz amp=0.45 (deep hard)", 2, 6000.0, 0.45, 120, None),
        ("Tw 12kHz amp=0.25 (HF Le)",    2, 12000.0, 0.25, 250, None),
        ("Tw 6kHz Ts=100 (wide soft)",   2, 6000.0, 0.22, 300, [("LSM", P2+4, 100.0)]),
        ("Tw 6kHz Th=150 (wide W=30)",   2, 6000.0, 0.22, 420, [("LSM", P2+3, 150.0)]),
        ("Tw 6kHz cool SR=1000ms",       2, 6000.0, -0.35, 150, [("LSM", 1048578, 1000.0), ("LSM", P2+26, 20.0)]),
        ("Wf 500Hz amp=0.65 (hard cut)", 0, 500.0, 0.65, 320, None),
    ]
    for label, ch, freq, amp, n_blk, ex in synth_cases:
        n = n_blk * 256
        buf = array.array("f", [0.0]) * (n * 4)
        w = 2.0 * math.pi * freq / FS
        for k in range(n_blk):
            a_k = (0.35 if k < 74 else 0.05) if amp < 0 else amp
            for j in range(256):
                i = k * 256 + j
                buf[i * 4 + ch] = a_k * math.sin(w * i)
        ov = ov_to + list(ex or [])
        yr = oracle.run_box("LSM", buf, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov)
        yo = run_old(params, buf, overrides=ov)
        yn = run_new(lib, params, buf, overrides=ov)
        _, mo, co = snr_ch(yr, yo)
        _, mn, cn = snr_ch(yr, yn)
        print(f"  {label:30s}: OLD={co[ch]:6.2f} dB (max {mo:.2e}) -> NEW={cn[ch]:6.2f} dB (max {mn:.2e}) [{cn[ch]-co[ch]:+6.2f} dB]")


if __name__ == "__main__":
    main()
