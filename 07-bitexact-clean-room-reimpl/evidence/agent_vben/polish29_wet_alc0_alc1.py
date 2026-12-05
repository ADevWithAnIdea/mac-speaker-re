import array
import ctypes
import math
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]

# Compile a small C helper for vvtanhf vs tanhf and ALC variants!
C_SRC = SCRATCH / "wet_probe.c"
DYLIB = SCRATCH / "libwet_probe.dylib"
C_SRC.write_text(r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>

#pragma STDC FP_CONTRACT OFF

void apply_nld3_tanhf(const float *u, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = 3.8f * tanhf(0.8f * u[i]);
}
void apply_nld3_vvtanhf(const float *u, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = 0.8f * u[i];
    vvtanhf(y, y, &n);
    for (int i = 0; i < n; i++) y[i] = 3.8f * y[i];
}
void apply_nld3_f64(const float *u, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = (float)(3.8 * tanh(0.8 * (double)u[i]));
}
void apply_nld3_fast_tanh(const float *u, float *y, int n) {
    /* Check if (exp(2x)-1)/(exp(2x)+1) */
    for (int i = 0; i < n; i++) {
        float e = expf(1.6f * u[i]);
        y[i] = 3.8f * ((e - 1.0f) / (e + 1.0f));
    }
}

void run_alc_env(
    const float *x, float *out, size_t n,
    float a_att, float b_att, float a_rel, float b_rel,
    int H, float th, float init_val, int mode
) {
    float s1 = init_val, s2 = init_val;
    int hold = H;
    for (size_t k = 0; k < n; k++) {
        float ax = fabsf(x[k]);
        float s1_old = s1;
        if (ax > s1) {
            if (mode == 0)      s1 = s1 + a_att * (ax - s1);
            else if (mode == 1) s1 = fmaf(a_att, ax - s1, s1);
            else if (mode == 2) s1 = b_att * s1 + a_att * ax;
            else                s1 = fmaf(b_att, s1, a_att * ax);

            int fast2 = (s1_old > s2);
            float a2 = fast2 ? a_att : a_rel;
            float b2 = fast2 ? b_att : b_rel;
            if (mode == 0)      s2 = s2 + a2 * (s1 - s2);
            else if (mode == 1) s2 = fmaf(a2, s1 - s2, s2);
            else if (mode == 2) s2 = b2 * s2 + a2 * s1;
            else                s2 = fmaf(b2, s2, a2 * s1);
            hold = H;
        } else {
            if (hold > 0) {
                if (ax > th * s1) hold = H;
                else hold--;
            } else {
                if (mode == 0)      s1 = s1 + a_rel * (ax - s1);
                else if (mode == 1) s1 = fmaf(a_rel, ax - s1, s1);
                else if (mode == 2) s1 = b_rel * s1 + a_rel * ax;
                else                s1 = fmaf(b_rel, s1, a_rel * ax);
            }
            if (mode == 0)      s2 = s2 + a_rel * (s1 - s2);
            else if (mode == 1) s2 = fmaf(a_rel, s1 - s2, s2);
            else if (mode == 2) s2 = b_rel * s2 + a_rel * s1;
            else                s2 = fmaf(b_rel, s2, a_rel * s1);
        }
        out[k] = s2;
    }
}
""")
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(C_SRC), "-framework", "Accelerate", "-lm", "-o", str(DYLIB)], check=True)
lib_w = ctypes.CDLL(str(DYLIB))
for fn in ("apply_nld3_tanhf", "apply_nld3_vvtanhf", "apply_nld3_f64", "apply_nld3_fast_tanh"):
    getattr(lib_w, fn).argtypes = [_f32p, _f32p, ctypes.c_int]
lib_w.run_alc_env.argtypes = [
    _f32p, _f32p, ctypes.c_size_t,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int,
]


def design_butt_hp_exact1(fc, order, sr, exact_1st=True):
    """Exact float32 beta/gamma Butterworth HPF with exact 1st-order b0 = (1 - a1) * 0.5f."""
    w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(sr))
    sn = libm.sinf(ctypes.c_float(w0))
    cs = libm.cosf(ctypes.c_float(w0))
    sos = []
    for j in range(order // 2):
        ang = f32(f32(2 * j + 1) * f32(f32(math.pi) / f32(2 * order)))
        s_ang = libm.sinf(ctypes.c_float(ang))
        alpha = f32(sn * s_ang)
        beta = f32(0.5 * f32(f32(1.0 - alpha) / f32(1.0 + alpha)))
        gamma = f32(f32(0.5 + beta) * cs)
        b0 = f32(0.5 * f32(f32(0.5 + beta) + gamma))
        b1 = f32(-2.0 * b0)
        sos.append((b0, b1, b0, f32(-2.0 * gamma), f32(2.0 * beta)))
    if order % 2 == 1:
        k = libm.tanf(ctypes.c_float(f32(0.5 * w0)))
        a1 = f32(f32(k - 1.0) / f32(k + 1.0))
        if exact_1st:
            b0 = f32(f32(1.0 - a1) * 0.5)
        else:
            b0 = f32(1.0 / f32(k + 1.0))
        sos.append((b0, f32(-b0), f32(0.0), a1, f32(0.0)))
    return sos


def design_butt_lp_exact1(fc, order, sr, exact_1st=True):
    """Exact float32 beta/gamma Butterworth LPF with exact 1st-order b0 = (1 + a1) * 0.5f."""
    w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(sr))
    sn = libm.sinf(ctypes.c_float(w0))
    cs = libm.cosf(ctypes.c_float(w0))
    sos = []
    for j in range(order // 2):
        ang = f32(f32(2 * j + 1) * f32(f32(math.pi) / f32(2 * order)))
        s_ang = libm.sinf(ctypes.c_float(ang))
        alpha = f32(sn * s_ang)
        beta = f32(0.5 * f32(f32(1.0 - alpha) / f32(1.0 + alpha)))
        gamma = f32(f32(0.5 + beta) * cs)
        b0 = f32(0.5 * f32(f32(0.5 + beta) - gamma))
        b1 = f32(2.0 * b0)
        sos.append((b0, b1, b0, f32(-2.0 * gamma), f32(2.0 * beta)))
    if order % 2 == 1:
        k = libm.tanf(ctypes.c_float(f32(0.5 * w0)))
        a1 = f32(f32(k - 1.0) / f32(k + 1.0))
        if exact_1st:
            b0 = f32(f32(1.0 + a1) * 0.5)
        else:
            b0 = f32(k / f32(k + 1.0))
        sos.append((b0, b0, f32(0.0), a1, f32(0.0)))
    return sos


def main():
    fc = 119.65323638916016
    f_hi = 374.98126220703125
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    ell = [(f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in [sd[3], sd[2], sd[1]]] + [
        (f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))
    ]
    lp8_48 = butt_lp_exact(fc, 4) * 2

    # =========================================================================
    # 1. Monitor = 3, ALC = 0 on 60 Hz & 80 Hz sines (amp=0.05, 0.3, 0.8) + system_sounds!
    #    First check block-size sensitivity of Monitor=3 (ALC=0): bs=1 vs bs=6 vs bs=48 vs bs=512!
    # =========================================================================
    print("=== 1. Monitor=3 (ALC=0) block-size dependence on 60 Hz sine (N=12000) ===")
    N = 12000
    s60 = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = f32(0.4 * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
        s60[2 * i] = v; s60[2 * i + 1] = v
    ref512 = oracle.deinterleave(oracle.run_box("VirtBass", s60, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)]), 2)[0]
    for bs in [1, 4, 6, 8, 24, 48, 256, 512]:
        o = oracle.deinterleave(oracle.run_box("VirtBass", s60, block_size=bs, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)]), 2)[0]
        st = oracle.compare_f32(ref512, o)
        print(f"  bs={bs:3d} vs 512: diffs={st['diffs']:5d}/{N}, snr={st['snr_db']:6.2f} dB, max_abs={st['max_abs']:.3e}")

    # Now test NLD3 variants + Butt1 exact_1st + Wet_BP section ordering on 60 Hz (amp=0.05, 0.4, 0.9) & system_sounds (Mon=3, ALC=0)!
    print("\n=== 2. Monitor=3 (ALC=0): NLD3 (tanhf vs vvtanhf vs f64) x Butt1 exact_1st x BP section order ===")
    # Prepare 3 test signals: 60Hz amp=0.4, 80Hz amp=0.9, system_sounds 96k fr
    s80 = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = f32(0.9 * math.sin(2.0 * math.pi * 80.0 * i / 48000.0))
        s80[2 * i] = v; s80[2 * i + 1] = v
    x_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32")[:96000 * 2]

    tests = []
    for name, sig in [("60Hz_0.4", s60), ("80Hz_0.9", s80), ("sys_2s", x_sys)]:
        oo = oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)]), 2)[0]
        inL, inR = oracle.deinterleave(sig, 2)
        N_ = len(inL); K_ = (N_ + 5) // 6
        xm = array.array("f", [f32(0.5 * (inL[i] + inR[i])) for i in range(N_)])
        yl = run_t3(lib_bq, lp8_48, xm, 512)
        y8 = array.array("f", [yl[6 * k] for k in range(K_)])
        tests.append((name, N_, K_, oo, y8))

    for exact1 in [False, True]:
        hp8 = design_butt_hp_exact1(fc, 3, 8000.0, exact_1st=exact1)
        lp8 = design_butt_lp_exact1(f_hi, 3, 8000.0, exact_1st=exact1)
        for nld_name in ["apply_nld3_tanhf", "apply_nld3_vvtanhf", "apply_nld3_f64", "apply_nld3_fast_tanh"]:
            nld_fn = getattr(lib_w, nld_name)
            for bp_name, bp_secs in [
                ("hp2,1,2,1 + lp2,1,2,1", hp8 + hp8 + lp8 + lp8),
                ("hp2,2,1,1 + lp2,2,1,1", [hp8[0], hp8[0], hp8[1], hp8[1], lp8[0], lp8[0], lp8[1], lp8[1]]),
                ("hp1,2,1,2 + lp1,2,1,2", [hp8[1], hp8[0], hp8[1], hp8[0], lp8[1], lp8[0], lp8[1], lp8[0]]),
            ]:
                if not exact1 and bp_name != "hp2,1,2,1 + lp2,1,2,1":
                    continue
                if nld_name != "apply_nld3_tanhf" and nld_name != "apply_nld3_vvtanhf" and bp_name != "hp2,1,2,1 + lp2,1,2,1":
                    continue
                snrs = []
                for tname, N_, K_, oo, y8 in tests:
                    w8 = array.array("f", [0.0]) * K_
                    nld_fn((ctypes.c_float * K_).from_buffer(y8), (ctypes.c_float * K_).from_buffer(w8), K_)
                    # Run BP at bs=85 (matching 512/6) vs bs=1
                    w_bp = run_t3(lib_bq, bp_secs, w8, 85)
                    # Two odd-order delays (z^-2) + polarity (-1)
                    wet = array.array("f", [0.0, 0.0] + [f32(-v) for v in w_bp[:-2]])
                    up = array.array("f", [0.0]) * N_
                    for k in range(K_): up[6 * k] = f32(6.0 * wet[k])
                    pred = run_t3(lib_bq, ell, up, 512)
                    snrs.append(f"{tname}:{oracle.compare_f32(oo, pred)['snr_db']:6.2f}")
                print(f"  ex1={int(exact1)} {nld_name[11:]:10s} {bp_name:22s} | " + " | ".join(snrs))

    # =========================================================================
    # 3. Also test p5=4, p6=4 (EVEN orders, NO Butt1 at all!) on Monitor=3, ALC=0
    #    to cleanly isolate NLD3 (tanhf vs vvtanhf vs f64) WITHOUT Butt1 interference!
    # =========================================================================
    print("\n=== 3. PURE NLD3 isolation: p5=4, p6=4 (NO Butt1!), ALC=0, Mon=3 ===")
    hp8_2 = design_butt_hp_exact1(fc, 2, 8000.0)
    lp8_2 = design_butt_lp_exact1(f_hi, 2, 8000.0)
    for tname, sig in [("60Hz_0.4", s60), ("80Hz_0.9", s80)]:
        oo = oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
        ]), 2)[0]
        inL, inR = oracle.deinterleave(sig, 2)
        N_ = len(inL); K_ = (N_ + 5) // 6
        xm = array.array("f", [f32(0.5 * (inL[i] + inR[i])) for i in range(N_)])
        yl = run_t3(lib_bq, lp8_48, xm, 512)
        y8 = array.array("f", [yl[6 * k] for k in range(K_)])
        for nld_name in ["apply_nld3_tanhf", "apply_nld3_vvtanhf", "apply_nld3_f64", "apply_nld3_fast_tanh"]:
            w8 = array.array("f", [0.0]) * K_
            getattr(lib_w, nld_name)((ctypes.c_float * K_).from_buffer(y8), (ctypes.c_float * K_).from_buffer(w8), K_)
            w_bp = run_t3(lib_bq, hp8_2 + hp8_2 + lp8_2 + lp8_2, w8, 85)
            up = array.array("f", [0.0]) * N_
            for k in range(K_): up[6 * k] = f32(6.0 * w_bp[k])
            pred = run_t3(lib_bq, ell, up, 512)
            st = oracle.compare_f32(oo, pred)
            print(f"  {tname:8s} {nld_name[11:]:10s}: snr={st['snr_db']:6.2f} dB, max_abs={st['max_abs']:.3e}")


if __name__ == "__main__":
    main()
