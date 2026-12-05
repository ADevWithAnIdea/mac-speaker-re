import array
import cmath
import ctypes
import math
import random
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")


def build_helper():
    c_src = SCRATCH / "biquad_test.c"
    dylib = SCRATCH / "libbiquad_test.dylib"
    c_src.write_text(r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
} Tier3Bq;

static void t3_init(Tier3Bq *bq, float b0, float b1, float b2, float a1, float a2) {
    bq->b0 = b0; bq->b1 = b1; bq->b2 = b2; bq->a1 = a1; bq->a2 = a2;
    bq->z1 = 0.0f; bq->z2 = 0.0f;
    double hd[8], C1d[8], C2d[8], z1d = 0.0, z2d = 0.0;
    for (int i = 0; i < 8; i++) {
        double xi = (i == 0) ? 1.0 : 0.0;
        double out = (double)b0 * xi + z1d;
        z1d = (double)b1 * xi - (double)a1 * out + z2d;
        z2d = (double)b2 * xi - (double)a2 * out;
        hd[i] = out;
    }
    C1d[0] = 1.0; C1d[1] = -(double)a1;
    C2d[0] = 0.0; C2d[1] = 1.0;
    for (int i = 2; i < 8; i++) {
        C1d[i] = -(double)a1 * C1d[i - 1] - (double)a2 * C1d[i - 2];
        C2d[i] = -(double)a1 * C2d[i - 1] - (double)a2 * C2d[i - 2];
    }
    for (int i = 0; i < 8; i++) {
        bq->H[i] = (float)hd[i];
        bq->C1[i] = (float)C1d[i];
        bq->C2[i] = (float)C2d[i];
    }
}

static void t3_proc(Tier3Bq *bq, const float *x, float *y, size_t n) {
    const float b0 = bq->b0, b1 = bq->b1, b2 = bq->b2, a1 = bq->a1, a2 = bq->a2;
    const float *H = bq->H, *C1 = bq->C1, *C2 = bq->C2;
    float z1 = bq->z1, z2 = bq->z2;
    size_t i = 0;
    while (i + 8 <= n) {
        const float *xb = x + i; float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = fmaf(H[k - j], xb[j], acc);
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        for (int k = 4; k < 8; k++) {
            float A = H[k] * xb[0];
            A = fmaf(H[k - 1], xb[1], A);
            A = fmaf(H[k - 2], xb[2], A);
            A = fmaf(H[k - 3], xb[3], A);
            A = fmaf(C1[k], z1, A);
            float B = H[k - 4] * xb[4];
            B = fmaf(C2[k], z2, B);
            if (k >= 5) B = fmaf(H[k - 5], xb[5], B);
            if (k >= 6) B = fmaf(H[k - 6], xb[6], B);
            if (k >= 7) B = fmaf(H[k - 7], xb[7], B);
            yb[k] = A + B;
        }
        z1 = fmaf(-a1, yb[7], fmaf(-a2, yb[6], fmaf(b1, xb[7], b2 * xb[6])));
        z2 = fmaf(-a2, yb[7], b2 * xb[7]);
        i += 8;
    }
    while (i + 4 <= n) {
        const float *xb = x + i; float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = fmaf(H[k - j], xb[j], acc);
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        z1 = fmaf(-a1, yb[3], fmaf(-a2, yb[2], fmaf(b1, xb[3], b2 * xb[2])));
        z2 = fmaf(-a2, yb[3], b2 * xb[3]);
        i += 4;
    }
    while (i < n) {
        float xi = x[i];
        float out = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, out, fmaf(b1, xi, z2));
        z2 = fmaf(b2, xi, -a2 * out);
        y[i] = out;
        i++;
    }
    bq->z1 = z1; bq->z2 = z2;
}

void run_t3_cascade(const float *coeffs5, size_t M, const float *in, float *out, size_t N, size_t bs) {
    Tier3Bq *bqs = (Tier3Bq *)calloc(M, sizeof(Tier3Bq));
    for (size_t m = 0; m < M; m++) {
        t3_init(&bqs[m], coeffs5[5*m+0], coeffs5[5*m+1], coeffs5[5*m+2], coeffs5[5*m+3], coeffs5[5*m+4]);
    }
    float *tmp_a = (float *)malloc(bs * sizeof(float));
    float *tmp_b = (float *)malloc(bs * sizeof(float));
    for (size_t pos = 0; pos < N; pos += bs) {
        size_t n = (pos + bs <= N) ? bs : (N - pos);
        memcpy(tmp_a, in + pos, n * sizeof(float));
        for (size_t m = 0; m < M; m++) {
            t3_proc(&bqs[m], tmp_a, tmp_b, n);
            float *sw = tmp_a; tmp_a = tmp_b; tmp_b = sw;
        }
        memcpy(out + pos, tmp_a, n * sizeof(float));
    }
    free(tmp_a); free(tmp_b); free(bqs);
}

void run_biquadm_1ch(const double *coeffs5, size_t M, const float *in, float *out, size_t N, size_t bs) {
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(coeffs5, M, 1);
    for (size_t pos = 0; pos < N; pos += bs) {
        size_t n = (pos + bs <= N) ? bs : (N - pos);
        const float *ins[1] = { in + pos };
        float *outs[1] = { out + pos };
        vDSP_biquadm(setup, ins, 1, outs, 1, n);
    }
    vDSP_biquadm_DestroySetup(setup);
}
""")
    subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_src), "-framework", "Accelerate", "-lm", "-o", str(dylib)], check=True)
    lib = ctypes.CDLL(str(dylib))
    _f32p = ctypes.POINTER(ctypes.c_float)
    _f64p = ctypes.POINTER(ctypes.c_double)
    lib.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
    lib.run_biquadm_1ch.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
    return lib


def f32(x): return ctypes.c_float(x).value


def elliptic_k(m):
    a, b = 1.0, math.sqrt(1.0 - m)
    for _ in range(30):
        a, b = 0.5 * (a + b), math.sqrt(a * b)
        if abs(a - b) < 1e-15: break
    return math.pi / (2.0 * a)


def ellip_sn_cn_dn(u, m):
    a, b, c = [1.0], [math.sqrt(1.0 - m)], [math.sqrt(m)]
    while abs(c[-1]) > 1e-15 and len(a) < 30:
        an = 0.5 * (a[-1] + b[-1])
        bn = math.sqrt(a[-1] * b[-1])
        cn_ = 0.5 * (a[-1] - b[-1])
        a.append(an)
        b.append(bn)
        c.append(cn_)
    N = len(a) - 1
    phi = (2 ** N) * a[N] * u
    for n in range(N, 0, -1):
        phi = 0.5 * (phi + cmath.asin((c[n] / a[n]) * cmath.sin(phi)))
    sn = cmath.sin(phi)
    cn = cmath.cos(phi)
    dn = cmath.sqrt(1.0 - m * sn * sn)
    return sn, cn, dn


def elliptic_lp_sos(order, rp_db, rs_db, fp_hz, sr=48000.0):
    ep = math.sqrt(10.0 ** (rp_db / 10.0) - 1.0)
    es = math.sqrt(10.0 ** (rs_db / 10.0) - 1.0)
    k1 = ep / es
    K1 = elliptic_k(k1 * k1)
    K1p = elliptic_k(1.0 - k1 * k1)
    target = order * (K1 / K1p)
    lo, hi = 1e-12, 1.0 - 1e-12
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if elliptic_k(mid) / elliptic_k(1.0 - mid) < target: lo = mid
        else: hi = mid
    m = 0.5 * (lo + hi)
    k = math.sqrt(m)
    K = elliptic_k(m)
    vlo, vhi = 0.0, K1p * (1.0 - 1e-12)
    for _ in range(100):
        vm = 0.5 * (vlo + vhi)
        sn_v, cn_v, _ = ellip_sn_cn_dn(vm, 1.0 - k1 * k1)
        if (sn_v / cn_v).real < 1.0 / ep: vlo = vm
        else: vhi = vm
    v0 = 0.5 * (vlo + vhi) * (K / (order * K1))
    wa = math.tan(math.pi * fp_hz / sr)
    sos = []
    if order % 2 == 1:
        sn_v, cn_v, _ = ellip_sn_cn_dn(v0, 1.0 - m)
        p0 = -(sn_v / cn_v).real * wa
        a0 = 1.0 - p0
        b0 = -p0 / a0
        a1 = (-1.0 - p0) / a0
        sos.append((b0, b0, 0.0, a1, 0.0))
    for i in range(1, order // 2 + 1):
        u_i = (2 * i - 1) * K / order
        sn_u, cn_u, dn_u = ellip_sn_cn_dn(u_i, m)
        cd_u = (cn_u / dn_u).real
        z_im = wa / (k * cd_u)
        sn_p, cn_p, dn_p = ellip_sn_cn_dn(complex(u_i, -v0), m)
        p = 1j * (cn_p / dn_p) * wa
        if p.real > 0: p = complex(-p.real, p.imag)
        p2 = p.real * p.real + p.imag * p.imag
        z2 = z_im * z_im
        g_dc = p2 / z2
        a0 = 1.0 - 2.0 * p.real + p2
        a1 = (2.0 * p2 - 2.0) / a0
        a2 = (1.0 + 2.0 * p.real + p2) / a0
        b0 = g_dc * (1.0 + z2) / a0
        b1 = g_dc * (2.0 * z2 - 2.0) / a0
        sos.append((b0, b1, b0, a1, a2))
    return sos


def butt_lp_bg(fc, order, sr=48000.0):
    w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(sr))
    sn = mp.libm.sinf(w0)
    cs = mp.libm.cosf(w0)
    sos = []
    for j in range(order // 2):
        d = f32(2.0 * mp.libm.sinf(f32(f32(2 * j + 1) * f32(math.pi) / f32(2 * order))))
        alpha = f32(f32(sn * f32(0.5)) * d)
        a2 = f32(f32(1.0 - alpha) / f32(1.0 + alpha))
        a1 = f32(-cs * f32(1.0 + a2))
        b0 = f32(f32(f32(1.0 + a1) + a2) * f32(0.25))
        sos.append((b0, f32(2.0 * b0), b0, a1, a2))
    if order % 2 == 1:
        k = math.tan(math.pi * fc / sr)
        a1 = f32((k - 1.0) / (k + 1.0))
        b0 = f32(k / (1.0 + k))
        sos.append((b0, b0, 0.0, a1, 0.0))
    return sos


def run_t3(lib, sos, x, bs):
    M = len(sos)
    c = (ctypes.c_float * (5 * M))()
    for i, s in enumerate(sos):
        for k in range(5): c[5 * i + k] = s[k]
    out = array.array("f", [0.0]) * len(x)
    lib.run_t3_cascade(c, M, mp.as_f32_ptr(x), mp.as_f32_ptr(out), len(x), bs)
    return out


def run_bqm(lib, sos, x, bs):
    M = len(sos)
    c = (ctypes.c_double * (5 * M))()
    for i, s in enumerate(sos):
        for k in range(5): c[5 * i + k] = s[k]
    out = array.array("f", [0.0]) * len(x)
    lib.run_biquadm_1ch(c, M, mp.as_f32_ptr(x), mp.as_f32_ptr(out), len(x), bs)
    return out


def main():
    lib = build_helper()
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    print("=== Elliptic N=7 (Rp=1dB, Rs=100dB, fp=2000Hz) SOS ===")
    for i, s in enumerate(ell7):
        print(f"  sec {i}: b=({s[0]:.8f}, {s[1]:.8f}, {s[2]:.8f}) a=(1, {s[3]:.8f}, {s[4]:.8f})")

    # Test Monitor=2 on imp_mid (p3=4, fc=230) AND stock (p3=8, fc=119.65)!
    N = 2048
    imp_mid = array.array("f", [0.0] * (N * 2))
    imp_mid[0] = 1.0; imp_mid[1] = 1.0
    x_imp = array.array("f", [1.0] + [0.0] * (N - 1))

    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc_st = float(params[2]["val"])

    for label, fc, ord_half, overrides in [
        ("p3=4 fc=230", 230.0, 2, [("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)]),
        ("STOCK p3=8",  fc_st, 4, [("VirtBass", 1, 2.0)]),
    ]:
        print(f"\n=== Testing Monitor=2 ({label}) ===")
        ref512 = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=overrides), 2)[0]
        ref1 = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=1, overrides=overrides), 2)[0]

        lp_sos = butt_lp_bg(fc, ord_half) * 2
        # Try BOTH vDSP_biquadm and tier3 for LP, and tier3 vs vDSP_biquadm for ell7 (both orders of ell7!)
        ell7_rev = list(reversed(ell7))
        for lp_eng in ("bqm", "t3"):
            for ai_eng in ("t3", "bqm"):
                for ai_ord, ell in [("1st..2nd", ell7), ("2nd..1st", ell7_rev)]:
                    # Multiply gain 6 into upsample or into first section
                    y_lp = run_bqm(lib, lp_sos, x_imp, 512) if lp_eng == "bqm" else run_t3(lib, lp_sos, x_imp, 512)
                    up = array.array("f", [0.0]) * N
                    for i in range(0, N, 6):
                        up[i] = f32(6.0 * y_lp[i])
                    pred = run_t3(lib, ell, up, 512) if ai_eng == "t3" else run_bqm(lib, ell, up, 512)
                    c = oracle.compare_f32(ref512, pred)
                    print(f"  LP={lp_eng:3s} AI={ai_eng:3s} ord={ai_ord:8s}: max_abs={c['max_abs']:.3e} SNR={c['snr_db']:7.2f}dB first={c['first_diff']}")


if __name__ == "__main__":
    main()
