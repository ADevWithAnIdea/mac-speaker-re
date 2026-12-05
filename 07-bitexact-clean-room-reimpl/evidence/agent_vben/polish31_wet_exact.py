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
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip
from polish29_wet_alc0_alc1 import design_butt_hp_exact1, design_butt_lp_exact1

# Build a fast, exact per-block C probe for Monitor=3 (ALC=0 and ALC=1) with configurable options!
C_SRC = SCRATCH / "wet_exact_probe.c"
DYLIB = SCRATCH / "libwet_exact_probe.dylib"
C_SRC.write_text(r"""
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
} LsmBq;

static void bq_init(LsmBq *bq, float b0, float b1, float b2, float a1, float a2) {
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
        bq->H[i] = (float)hd[i]; bq->C1[i] = (float)C1d[i]; bq->C2[i] = (float)C2d[i];
    }
}

static void bq_proc(LsmBq *bq, const float *x, float *y, size_t n) {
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

static void cascade_proc(LsmBq *bqs, int nsec, float *a, float *b, size_t n) {
    float *src = a, *dst = b;
    for (int s = 0; s < nsec; s++) {
        bq_proc(&bqs[s], src, dst, n);
        float *t = src; src = dst; dst = t;
    }
    if (src != a) memcpy(a, src, n * sizeof(float));
}

typedef struct {
    float s1, s2;
    int hold;
} AlcSt;

static inline float alc_step(
    AlcSt *st, float x,
    float a_att, float b_att, float a_rel, float b_rel,
    int H, float th, int mode
) {
    float ax = fabsf(x);
    float s1 = st->s1, s2 = st->s2;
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
        st->hold = H;
    } else {
        if (st->hold > 0) {
            if (ax > th * s1) st->hold = H;
            else st->hold--;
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
    st->s1 = s1; st->s2 = s2;
    return s2;
}

/* Full Monitor=3 runner with exact block chunking!
 * nld_mode: 0=tanhf, 1=vvtanhf
 * alc_on: 0 or 1
 * alc_mode: 0=s+a(x-s), 1=fma(a,x-s,s), 2=b*s+a*x, 3=fma(b,s,a*x)
 * div_mode: 0=y/max(e,f) & s*(ei/max(eo,f)), 1=(s*ei)/max(eo,f), 2=y*(1/max(e,f)) & s*(ei*(1/max(eo,f)))
 * z_place: 0=z1_pre+pol_pre + z1_post, 1=both z1_post + pol_pre, 2=pol_post + z1_pre+z1_post
 */
void run_mon3(
    const float *in_interleaved, float *out_mono, size_t n_frames, size_t bs,
    const float *lp48_c, int n_lp48,
    const float *pre_c, int n_pre,
    const float *post_c, int n_post,
    const float *ell_c, int n_ell,
    int pre_pol, int pre_dly, int post_dly,
    int nld_mode, int alc_on, int alc_mode, int div_mode,
    float a_att, float b_att, float a_rel, float b_rel,
    int H, float th, float init_val, float floor_val,
    int pre_alc_order_swap /* 0: pre_pol/pre_dly after pre_c; 1: after hp before lp1 */
) {
    (void)pre_alc_order_swap;
    LsmBq lp48[16], pre[16], post[16], ell[8];
    for (int i = 0; i < n_lp48; i++) bq_init(&lp48[i], lp48_c[5*i], lp48_c[5*i+1], lp48_c[5*i+2], lp48_c[5*i+3], lp48_c[5*i+4]);
    for (int i = 0; i < n_pre; i++)  bq_init(&pre[i],  pre_c[5*i],  pre_c[5*i+1],  pre_c[5*i+2],  pre_c[5*i+3],  pre_c[5*i+4]);
    for (int i = 0; i < n_post; i++) bq_init(&post[i], post_c[5*i], post_c[5*i+1], post_c[5*i+2], post_c[5*i+3], post_c[5*i+4]);
    for (int i = 0; i < n_ell; i++)  bq_init(&ell[i],  ell_c[5*i],  ell_c[5*i+1],  ell_c[5*i+2],  ell_c[5*i+3],  ell_c[5*i+4]);

    float *b48a = (float *)malloc(bs * sizeof(float));
    float *b48b = (float *)malloc(bs * sizeof(float));
    size_t max8 = bs / 6 + 4;
    float *b8a = (float *)malloc(max8 * sizeof(float));
    float *b8b = (float *)malloc(max8 * sizeof(float));
    float *ei_buf = (float *)malloc(max8 * sizeof(float));

    AlcSt st_in = {init_val, init_val, H};
    AlcSt st_out = {init_val, init_val, H};
    int phase = 0;
    float z_pre = 0.0f, z_post = 0.0f;

    for (size_t pos = 0; pos < n_frames; pos += bs) {
        size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        for (size_t i = 0; i < m; i++) {
            b48a[i] = 0.5f * (in_interleaved[2*(pos+i)] + in_interleaved[2*(pos+i)+1]);
        }
        cascade_proc(lp48, n_lp48, b48a, b48b, m);

        int n8 = 0;
        int ph0 = phase;
        for (size_t i = 0; i < m; i++) {
            if (phase == 0) b8a[n8++] = b48a[i];
            phase++;
            if (phase == 6) phase = 0;
        }

        if (n8 > 0) {
            if (alc_on) {
                for (int k = 0; k < n8; k++) {
                    float y = b8a[k];
                    float ei = alc_step(&st_in, y, a_att, b_att, a_rel, b_rel, H, th, alc_mode);
                    ei_buf[k] = ei;
                    float d = (ei > floor_val) ? ei : floor_val;
                    float u = (div_mode == 2) ? (y * (1.0f / d)) : (y / d);
                    if (u > 1.2f) u = 1.2f;
                    else if (u < -1.2f) u = -1.2f;
                    b8a[k] = u;
                }
            }
            if (nld_mode == 1) {
                for (int k = 0; k < n8; k++) b8a[k] = 0.8f * b8a[k];
                vvtanhf(b8a, b8a, &n8);
                for (int k = 0; k < n8; k++) b8a[k] = 3.8f * b8a[k];
            } else {
                for (int k = 0; k < n8; k++) b8a[k] = 3.8f * tanhf(0.8f * b8a[k]);
            }

            cascade_proc(pre, n_pre, b8a, b8b, (size_t)n8);
            if (pre_pol < 0) {
                for (int k = 0; k < n8; k++) b8a[k] = -b8a[k];
            }
            if (pre_dly) {
                for (int k = 0; k < n8; k++) { float v = b8a[k]; b8a[k] = z_pre; z_pre = v; }
            }

            if (alc_on) {
                for (int k = 0; k < n8; k++) {
                    float sp = b8a[k];
                    float eo = alc_step(&st_out, sp, a_att, b_att, a_rel, b_rel, H, th, alc_mode);
                    float d = (eo > floor_val) ? eo : floor_val;
                    if (div_mode == 1)      b8a[k] = (sp * ei_buf[k]) / d;
                    else if (div_mode == 2) b8a[k] = sp * (ei_buf[k] * (1.0f / d));
                    else                    b8a[k] = sp * (ei_buf[k] / d);
                }
            }

            cascade_proc(post, n_post, b8a, b8b, (size_t)n8);
            if (post_dly) {
                for (int k = 0; k < n8; k++) { float v = b8a[k]; b8a[k] = z_post; z_post = v; }
            }
        }

        int ph = ph0, idx8 = 0;
        for (size_t i = 0; i < m; i++) {
            if (ph == 0) b48a[i] = 6.0f * b8a[idx8++];
            else b48a[i] = 0.0f;
            ph++;
            if (ph == 6) ph = 0;
        }
        cascade_proc(ell, n_ell, b48a, b48b, m);
        memcpy(out_mono + pos, b48a, m * sizeof(float));
    }

    free(b48a); free(b48b); free(b8a); free(b8b); free(ei_buf);
}
""")
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(C_SRC), "-framework", "Accelerate", "-lm", "-o", str(DYLIB)], check=True)
lib_we = ctypes.CDLL(str(DYLIB))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_we.run_mon3.argtypes = [
    _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t,
    _f32p, ctypes.c_int, _f32p, ctypes.c_int, _f32p, ctypes.c_int, _f32p, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_int,
]


def flat_f32(secs):
    a = array.array("f")
    for s in secs:
        a.extend(s)
    return a


def run_m3(x_inter, bs, lp48, pre, post, ell, pre_pol, pre_dly, post_dly,
           nld_mode=1, alc_on=0, alc_mode=0, div_mode=0,
           a_att=0.0, b_att=0.0, a_rel=0.0, b_rel=0.0,
           H=4001, th=0.9, init_val=0.001, floor_val=0.05):
    n_fr = len(x_inter) // 2
    out = array.array("f", [0.0]) * n_fr
    fl = flat_f32(lp48); fpr = flat_f32(pre); fpo = flat_f32(post); fel = flat_f32(ell)
    lib_we.run_mon3(
        (ctypes.c_float * len(x_inter)).from_buffer(x_inter),
        (ctypes.c_float * n_fr).from_buffer(out), n_fr, bs,
        (ctypes.c_float * len(fl)).from_buffer(fl), len(lp48),
        (ctypes.c_float * len(fpr)).from_buffer(fpr), len(pre),
        (ctypes.c_float * len(fpo)).from_buffer(fpo), len(post),
        (ctypes.c_float * len(fel)).from_buffer(fel), len(ell),
        pre_pol, pre_dly, post_dly,
        nld_mode, alc_on, alc_mode, div_mode,
        a_att, b_att, a_rel, b_rel, H, th, init_val, floor_val, 0,
    )
    return out


def main():
    fc = 119.65323638916016; f_hi = 374.98126220703125
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    ell = [(f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in [sd[3], sd[2], sd[1]]] + [
        (f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))
    ]
    lp8_48 = butt_lp_exact(fc, 4) * 2

    # 1. Monitor=3, ALC=0 with EXACT block chunking at bs=512 AND bs=48 AND bs=1!
    N = 12000
    s60 = array.array("f", [0.0] * (N * 2))
    s80 = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v6 = f32(0.4 * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
        v8 = f32(0.9 * math.sin(2.0 * math.pi * 80.0 * i / 48000.0))
        s60[2 * i] = v6; s60[2 * i + 1] = v6
        s80[2 * i] = v8; s80[2 * i + 1] = v8
    x_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32")[:96000 * 2]
    x_bas = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:96000 * 2]

    print("=== 1. Monitor=3, ALC=0 (Stock orders p3=8, p5=6, p6=6) at bs=512 with EXACT per-block n8 ===")
    oracles_a0 = {}
    for nm, sig in [("60Hz", s60), ("80Hz", s80), ("sys2s", x_sys), ("bas2s", x_bas)]:
        oracles_a0[nm] = oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)]), 2)[0]

    for exact1 in [False, True]:
        hp8 = design_butt_hp_exact1(fc, 3, 8000.0, exact_1st=exact1)
        lp8 = design_butt_lp_exact1(f_hi, 3, 8000.0, exact_1st=exact1)
        for nld_mode, nld_nm in [(0, "tanhf  "), (1, "vvtanhf")]:
            for order_nm, pre, post in [
                ("hp2121+lp21 / lp21", hp8 + hp8 + lp8, lp8),
                ("hp2211+lp21 / lp21", [hp8[0], hp8[0], hp8[1], hp8[1], lp8[0], lp8[1]], lp8),
                ("hp1212+lp12 / lp12", [hp8[1], hp8[0], hp8[1], hp8[0], lp8[1], lp8[0]], [lp8[1], lp8[0]]),
                ("hp2121+lp12 / lp12", hp8 + hp8 + [lp8[1], lp8[0]], [lp8[1], lp8[0]]),
            ]:
                if not exact1 and order_nm != "hp2121+lp21 / lp21":
                    continue
                if nld_mode == 0 and order_nm != "hp2121+lp21 / lp21":
                    continue
                res = []
                for nm, sig in [("60Hz", s60), ("80Hz", s80), ("sys2s", x_sys), ("bas2s", x_bas)]:
                    pred = run_m3(sig, 512, lp8_48, pre, post, ell, -1, 1, 1, nld_mode=nld_mode, alc_on=0)
                    res.append(f"{nm}:{oracle.compare_f32(oracles_a0[nm], pred)['snr_db']:6.2f}")
                print(f"  ex1={int(exact1)} {nld_nm} {order_nm:18s} | " + " | ".join(res))

    # 2. NOW Monitor=3, ALC=1 (Stock!) across system_sounds, speech, music_synth, bass_sines!
    print("\n=== 2. Monitor=3, ALC=1 (Stock, bs=512, 2.0s each) ===")
    caps = {}
    for cap in ("system_sounds_v100_Poff", "speech_v100_Poff", "music_synth_v100_Poff", "bass_sines_v100_Poff"):
        x = oracle.read_f32(oracle.CAPTURES_DIR / cap / "01_Norm.f32")[:96000 * 2]
        oo = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)]), 2)[0]
        caps[cap[:5]] = (x, oo)

    hp8 = design_butt_hp_exact1(fc, 3, 8000.0, exact_1st=True)
    lp8 = design_butt_lp_exact1(f_hi, 3, 8000.0, exact_1st=True)
    pre_best = hp8 + hp8 + lp8
    post_best = lp8

    ba_d = f32(math.exp(-2.5)); aa_d = f32(1.0 - math.exp(-2.5))
    ba_f = libm.expf(ctypes.c_float(-2.5)); aa_f = f32(1.0 - ba_f)
    br_d = f32(math.exp(-1.0 / 4000.0)); ar_d = f32(1.0 - math.exp(-1.0 / 4000.0))
    br_f = libm.expf(ctypes.c_float(f32(-1.0 / 4000.0))); ar_f = f32(1.0 - br_f)

    # First compare tanhf vs vvtanhf on ALC=1!
    for nld_mode, nld_nm in [(0, "tanhf  "), (1, "vvtanhf")]:
        for coeff_nm, aa, ba, ar, br in [("f64->f32", aa_d, ba_d, ar_d, br_d), ("f32_expf", aa_f, ba_f, ar_f, br_f)]:
            for alc_mode, am_nm in [(0, "s+a(x-s) "), (1, "fma(a,dx)"), (3, "fma(b,s) ")]:
                if nld_mode == 0 and (coeff_nm == "f32_expf" or alc_mode != 0):
                    continue
                res = []
                for nm, (x, oo) in caps.items():
                    pred = run_m3(x, 512, lp8_48, pre_best, post_best, ell, -1, 1, 1,
                                  nld_mode=nld_mode, alc_on=1, alc_mode=alc_mode, div_mode=0,
                                  a_att=aa, b_att=ba, a_rel=ar, b_rel=br, H=4001)
                    res.append(f"{nm}:{oracle.compare_f32(oo, pred)['snr_db']:6.2f}")
                print(f"  {nld_nm} {coeff_nm:8s} {am_nm} | " + " | ".join(res))

    # Sweep H, div_mode, and a_att/a_rel tweaks around best!
    print("\n=== 3. Sweep H & div_mode & exact a_rel tweaks (vvtanhf + f32_expf + fma(b,s,a*x)) ===")
    for H in [3999, 4000, 4001, 4002]:
        for div_mode in [0, 1, 2]:
            if H != 4001 and div_mode != 0:
                continue
            res = []
            for nm, (x, oo) in caps.items():
                pred = run_m3(x, 512, lp8_48, pre_best, post_best, ell, -1, 1, 1,
                              nld_mode=1, alc_on=1, alc_mode=3, div_mode=div_mode,
                              a_att=aa_f, b_att=ba_f, a_rel=ar_f, b_rel=br_f, H=H)
                res.append(f"{nm}:{oracle.compare_f32(oo, pred)['snr_db']:6.2f}")
            print(f"  H={H} div={div_mode} | " + " | ".join(res))


if __name__ == "__main__":
    main()
