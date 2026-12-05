import array
import ctypes
import math
import struct
import subprocess
import sys
from itertools import permutations
from pathlib import Path
import numpy as np
from scipy.signal import ellip, ellipap, sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32hex(x):
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def build_nld_probe():
    c_src = SCRATCH / "nld_probe.c"
    dylib = SCRATCH / "libnld_probe.dylib"
    c_src.write_text(r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#pragma STDC FP_CONTRACT OFF

void nld3_tanhf(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = 3.8f * tanhf(0.8f * x[i]);
}
void nld3_vvtanhf(const float *x, float *y, int n) {
    float *tmp = (float *)malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) tmp[i] = 0.8f * x[i];
    vvtanhf(y, tmp, &n);
    for (int i = 0; i < n; i++) y[i] = 3.8f * y[i];
    free(tmp);
}
void nld3_tanhd(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = (float)(3.8 * tanh(0.8 * (double)x[i]));
}
void nld3_expf(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) {
        float e = expf(1.6f * x[i]);
        y[i] = 3.8f * ((e - 1.0f) / (e + 1.0f));
    }
}
void nld3_expf2(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) {
        float u = 0.8f * x[i];
        float ep = expf(u), em = expf(-u);
        y[i] = 3.8f * ((ep - em) / (ep + em));
    }
}
""")
    subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_src), "-framework", "Accelerate", "-lm", "-o", str(dylib)], check=True)
    lib = ctypes.CDLL(str(dylib))
    for fn in ("nld3_tanhf", "nld3_vvtanhf", "nld3_tanhd", "nld3_expf", "nld3_expf2"):
        getattr(lib, fn).argtypes = [_f32p, _f32p, ctypes.c_int]
    return lib


def main():
    # =========================================================================
    # PART 1: H_AI — test 6.0 AFTER H_AI & natural bilinear b0_i on white noise!
    # =========================================================================
    rng = np.random.default_rng(777)
    N = 1024
    s_wn = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm[i] = v

    m2_1 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_512 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]

    lp4 = butt_lp_exact(230.0, 2) * 2
    yl1 = run_t3(lib_bq, lp4, xm, 1)
    yl5 = run_t3(lib_bq, lp4, xm, 512)
    up1_6 = array.array("f", [0.0] * N); up5_6 = array.array("f", [0.0] * N)
    up1_1 = array.array("f", [0.0] * N); up5_1 = array.array("f", [0.0] * N)
    for k in range(0, N, 6):
        up1_6[k] = f32(6.0 * yl1[k]); up5_6[k] = f32(6.0 * yl5[k])
        up1_1[k] = yl1[k];            up5_1[k] = yl5[k]

    # Natural bilinear sections from analog prototype!
    z_a, p_a, k_a = ellipap(7, 1.0, 100.0)
    wa = math.tan(math.pi / 24.0)
    rp_a = [v.real for v in p_a if abs(v.imag) < 1e-9][0] * wa
    cp_a = sorted([v * wa for v in p_a if v.imag > 1e-9], key=lambda v: abs((1+v)/(1-v)))
    cz_a = sorted([v * wa for v in z_a if v.imag > 1e-9], key=lambda v: -2*((1+v)/(1-v)).real, reverse=True)

    # Natural BLT: (1 + z^-1)/(1 - p0 + (-1-p0)z^-1) -> b0_0 = 1/(1-p0) * (-p0)?
    # Actually H(s) = k_a * prod(s^2 + wz^2) / [(s - p0) * prod(s^2 - 2Re(p)s + |p|^2)]
    # With k_a distributed as (-p0) * prod(|p|^2 / wz^2) (which is exact unity-DC!), wait natural unscaled BLT is:
    nat_secs = []
    # s0: (1 + z^-1) / (1 + a1 z^-1) with b0 = 1 / (1 - rp_a)
    a0_0 = 1.0 - rp_a
    nat_secs.append((1.0 / a0_0, 1.0 / a0_0, 0.0, (-1.0 - rp_a) / a0_0, 0.0))
    tot_nat_dc = (2.0 / a0_0) / (1.0 + (-1.0 - rp_a) / a0_0)
    for i in range(3):
        p_ = cp_a[i]; z_ = cz_a[i]
        p2 = p_.real**2 + p_.imag**2; z2 = z_.imag**2
        a0 = 1.0 - 2.0 * p_.real + p2
        b0_ = (1.0 + z2) / a0; b1_ = (2.0 * z2 - 2.0) / a0
        a1_ = (2.0 * p2 - 2.0) / a0; a2_ = (1.0 + 2.0 * p_.real + p2) / a0
        nat_secs.append((b0_, b1_, b0_, a1_, a2_))
        tot_nat_dc *= (2.0 * b0_ + b1_) / (1.0 + a1_ + a2_)
    # Scale s0 by 1 / tot_nat_dc (or 6 / tot_nat_dc)
    g_nat = 1.0 / tot_nat_dc

    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    sc_secs = [(f32(r[0]), f32(r[1]), f32(r[2]), f32(r[4]), f32(r[5])) for r in sos_sc]

    print("=== PART 1: H_AI — test 6.0 AFTER vs BEFORE, and natural BLT b0_i ===")
    for label, secs, mul6_post in [
        ("scipy_all_s0 (6 pre)",   sc_secs, False),
        ("scipy_all_s0 (6 post)",  sc_secs, True),
        ("nat_BLT_s0   (6 pre)",   [(f32(nat_secs[0][0]*g_nat), f32(nat_secs[0][1]*g_nat), 0.0, f32(nat_secs[0][3]), 0.0)] + [(f32(s[0]), f32(s[1]), f32(s[2]), f32(s[3]), f32(s[4])) for s in nat_secs[1:]], False),
        ("nat_BLT_s0   (6 post)",  [(f32(nat_secs[0][0]*g_nat), f32(nat_secs[0][1]*g_nat), 0.0, f32(nat_secs[0][3]), 0.0)] + [(f32(s[0]), f32(s[1]), f32(s[2]), f32(s[3]), f32(s[4])) for s in nat_secs[1:]], True),
    ]:
        b1 = (-1e9, None); b5 = (-1e9, None)
        for perm in permutations(range(4)):
            cand = [secs[i] for i in perm]
            p1 = run_t3(lib_bq, cand, up1_1 if mul6_post else up1_6, 1)
            p5 = run_t3(lib_bq, cand, up5_1 if mul6_post else up5_6, 512)
            if mul6_post:
                p1 = array.array("f", [f32(6.0 * v) for v in p1])
                p5 = array.array("f", [f32(6.0 * v) for v in p5])
            c1 = oracle.compare_f32(m2_1, p1)
            c5 = oracle.compare_f32(m2_512, p5)
            if c1["snr_db"] > b1[0]: b1 = (c1["snr_db"], perm, c1["max_ulp"])
            if c5["snr_db"] > b5[0]: b5 = (c5["snr_db"], perm, c5["max_ulp"])
        print(f"  {label:24s}: bs=1 {b1[0]:6.2f}dB (ulp={b1[2]:4d}, p={b1[1]}) | bs=512 {b5[0]:6.2f}dB (ulp={b5[2]:4d}, p={b5[1]})")

    # =========================================================================
    # PART 2: Probe exact NLD=3 transcendental (tanhf vs vvtanhf vs tanhd vs expf)!
    # =========================================================================
    print("\n=== PART 2: Exact NLD=3 transcendental at k=0 (impulse ratio vs NLD=1, ALC=0) ===")
    lib_nld = build_nld_probe()
    h_lp0 = 4.92299748e-8
    xs = [0.05, 0.1, 0.25, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0]
    x_arr = (ctypes.c_float * len(xs))(*[f32(v) for v in xs])
    cands = {}
    for fn in ("nld3_tanhf", "nld3_vvtanhf", "nld3_tanhd", "nld3_expf", "nld3_expf2"):
        y_arr = (ctypes.c_float * len(xs))()
        getattr(lib_nld, fn)(x_arr, y_arr, len(xs))
        cands[fn] = [y_arr[i] for i in range(len(xs))]

    # Check if ANY of tanhf / vvtanhf / tanhd / expf differ from each other!
    for fn in ("nld3_vvtanhf", "nld3_tanhd", "nld3_expf", "nld3_expf2"):
        ulps = [abs(struct.unpack("<i", struct.pack("<f", cands[fn][i]))[0] - struct.unpack("<i", struct.pack("<f", cands["nld3_tanhf"][i]))[0]) for i in range(len(xs))]
        print(f"  {fn:14s} vs tanhf max_ulp = {max(ulps)}, ulps = {ulps}")

    # Measure oracle NLD=3 vs NLD=1 ratio at k=0 (with p3=4, p5=4, p6=4, fc=230, bs=1)!
    # Better yet: compare oracle m3_nld3[0] directly against our C prediction using each NLD=3 function!
    # Wait: even cleaner: m3_nld3[0] / m3_nld1[0] * y0 = f(y0) to ~1 ULP!
    err_sum = {fn: 0.0 for fn in cands}
    for i, y0 in enumerate(xs):
        amp = f32(y0 / h_lp0)
        # Exact y0_actual from our 0-ULP LR4_LP(230):
        b0_lp = butt_lp_exact(230.0, 2)[0][0]
        y0_act = f32(f32(amp * b0_lp) * b0_lp)
        im = array.array("f", [0.0] * 64); im[0] = amp; im[1] = amp
        m1 = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=1, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 2, 230.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
        ]), 2)[0][0]
        m3 = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=1, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 2, 230.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 3.0)
        ]), 2)[0][0]
        fx_meas = (m3 / m1) * y0_act
        # Re-evaluate candidates at exact y0_act
        xa1 = (ctypes.c_float * 1)(y0_act)
        ya1 = (ctypes.c_float * 1)()
        row = []
        for fn in ("nld3_tanhf", "nld3_vvtanhf", "nld3_tanhd", "nld3_expf", "nld3_expf2"):
            getattr(lib_nld, fn)(xa1, ya1, 1)
            d = abs(fx_meas - ya1[0]) / fx_meas
            err_sum[fn] += d
            row.append(f"{fn[5:]}:{d:.1e}")
        if y0 in (0.1, 0.4, 1.0, 2.0):
            print(f"  y0={y0_act:.6f}: " + "  ".join(row))
    print("  Sum relative error across 11 pts:", {k[5:]: f"{v:.3e}" for k, v in err_sum.items()})

    # =========================================================================
    # PART 3: Test Butt1_HP/LP b0 = (1 ± a1)*0.5 on Wet_BP (system_sounds & speech, Mon=3 ALC=0)!
    # =========================================================================
    print("\n=== PART 3: Test Butt1 b0=(1±a1)/2 vs k/(1+k) on Wet_BP (Mon=3 ALC=0, bs=1 & bs=512) ===")
    from stages.stage02_virtbass import design_butt_hp_f32, design_butt_lp_f32, design_elliptic_ai_f32
    fc = 119.65323638916016; f_hi = 374.98126220703125
    ell = design_elliptic_ai_f32()
    lp4_st = butt_lp_exact(fc, 4) * 2

    d_sp = oracle.CAPTURES_DIR / "speech_v100_Poff"
    x_sp = oracle.read_f32(d_sp / "01_Norm.f32")[:48000 * 2]
    inL, inR = oracle.deinterleave(x_sp, 2)
    Nsp = len(inL); Ksp = (Nsp + 5) // 6
    xm_sp = array.array("f", [f32(0.5 * (inL[i] + inR[i])) for i in range(Nsp)])
    o_sp_1 = oracle.deinterleave(oracle.run_box("VirtBass", x_sp, block_size=1, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 9, 1.0)
    ]), 2)[0]
    yl_sp = run_t3(lib_bq, lp4_st, xm_sp, 1)
    u_sp = array.array("f", [abs(yl_sp[6 * k]) for k in range(Ksp)])

    for mode in ("old_k/(1+k)", "new_(1±a1)/2", "baked_z-1_in_1st"):
        hp3 = list(design_butt_hp_f32(fc, 3, 8000.0))
        lp3 = list(design_butt_lp_f32(f_hi, 3, 8000.0))
        if mode != "old_k/(1+k)":
            # Replace 1st-order b0 with (1 - a1)/2 for HP and (1 + a1)/2 for LP!
            a1_h = hp3[1][3]; b0_h = f32(f32(1.0 - a1_h) * 0.5)
            a1_l = lp3[1][3]; b0_l = f32(f32(1.0 + a1_l) * 0.5)
            if mode == "new_(1±a1)/2":
                hp3[1] = (b0_h, f32(-b0_h), 0.0, a1_h, 0.0)
                lp3[1] = (b0_l, b0_l, 0.0, a1_l, 0.0)
            else:
                # Bake z^-1 into one of the 1st-order sections: b = [0, b0, ±b0]!
                hp3[1] = (b0_h, f32(-b0_h), 0.0, a1_h, 0.0)
                lp3[1] = (b0_l, b0_l, 0.0, a1_l, 0.0)
        if mode == "baked_z-1_in_1st":
            hp3_d = [hp3[0], (0.0, hp3[1][0], hp3[1][1], hp3[1][3], 0.0)]
            lp3_d = [lp3[0], (0.0, lp3[1][0], lp3[1][1], lp3[1][3], 0.0)]
            w0 = run_t3(lib_bq, hp3 + hp3_d + lp3 + lp3_d, u_sp, 1)
            w = array.array("f", [f32(-v) for v in w0])
        else:
            w0 = run_t3(lib_bq, hp3 + hp3 + lp3 + lp3, u_sp, 1)
            w = array.array("f", [0.0, 0.0] + [f32(-v) for v in w0[:-2]])
        up = array.array("f", [0.0] * Nsp)
        for k in range(Ksp): up[6 * k] = f32(6.0 * w[k])
        pred = run_t3(lib_bq, ell, up, 1)
        c = oracle.compare_f32(o_sp_1, pred)
        print(f"  {mode:18s}: SNR={c['snr_db']:7.2f} dB, max_abs={c['max_abs']:.3e}")


if __name__ == "__main__":
    main()
