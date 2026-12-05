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

C_SRC = SCRATCH / "alc_exact_crack.c"
DYLIB = SCRATCH / "libalc_exact_crack.dylib"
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

/* Formula modes:
 * 0: s + a*(x - s)
 * 1: fmaf(a, x - s, s)
 * 2: b*s + a*x
 * 3: fmaf(b, s, a*x)
 * 4: fmaf(a, x, b*s)
 * 5: x + b*(s - x)
 * 6: fmaf(b, s - x, x)
 * 7: x - b*(x - s)
 * 8: double precision! (s + a*(x - s) in double)
 * 9: double precision with b*s + a*x
 * 10: s1_f32, but check (ax >= s1) instead of (ax > s1)
 * 11: s1_f32, check (s1_old >= s2) instead of (s1_old > s2)
 * 12: s1_f32, BOTH >=
 * 13: What if s1 = x (instant peak!) when ax > s1? (no, already ruled out by k_att sweep)
 */
static inline float upd_f32(float s, float x, float a, float b, int fmode) {
    switch (fmode) {
        case 0: return s + a * (x - s);
        case 1: return fmaf(a, x - s, s);
        case 2: return b * s + a * x;
        case 3: return fmaf(b, s, a * x);
        case 4: return fmaf(a, x, b * s);
        case 5: return x + b * (s - x);
        case 6: return fmaf(b, s - x, x);
        case 7: return x - b * (x - s);
        default: return s + a * (x - s);
    }
}

typedef struct { float s1, s2; double d1, d2; int hold; } AlcSt;

static inline float alc_step(
    AlcSt *st, float x,
    float a_att, float b_att, float a_rel, float b_rel,
    double da_att, double db_att, double da_rel, double db_rel,
    int H, float th, int fmode, int cmp_ge
) {
    if (fmode == 8 || fmode == 9) {
        double ax = fabs((double)x);
        double s1 = st->d1, s2 = st->d2;
        double s1_old = s1;
        if (cmp_ge ? (ax >= s1) : (ax > s1)) {
            s1 = (fmode == 8) ? (s1 + da_att * (ax - s1)) : (db_att * s1 + da_att * ax);
            int f2 = cmp_ge ? (s1_old >= s2) : (s1_old > s2);
            double a2 = f2 ? da_att : da_rel, b2 = f2 ? db_att : db_rel;
            s2 = (fmode == 8) ? (s2 + a2 * (s1 - s2)) : (b2 * s2 + a2 * s1);
            st->hold = H;
        } else {
            if (st->hold > 0) {
                if (ax > (double)th * s1) st->hold = H;
                else st->hold--;
            } else {
                s1 = (fmode == 8) ? (s1 + da_rel * (ax - s1)) : (db_rel * s1 + da_rel * ax);
            }
            s2 = (fmode == 8) ? (s2 + da_rel * (s1 - s2)) : (db_rel * s2 + da_rel * s1);
        }
        st->d1 = s1; st->d2 = s2;
        return (float)s2;
    }

    float ax = fabsf(x);
    float s1 = st->s1, s2 = st->s2;
    float s1_old = s1;
    int att = (cmp_ge & 1) ? (ax >= s1) : (ax > s1);
    if (att) {
        s1 = upd_f32(s1, ax, a_att, b_att, fmode);
        int f2 = (cmp_ge & 2) ? (s1_old >= s2) : (s1_old > s2);
        s2 = upd_f32(s2, s1, f2 ? a_att : a_rel, f2 ? b_att : b_rel, fmode);
        st->hold = H;
    } else {
        if (st->hold > 0) {
            if ((cmp_ge & 4) ? (ax >= th * s1) : (ax > th * s1)) st->hold = H;
            else st->hold--;
        } else {
            s1 = upd_f32(s1, ax, a_rel, b_rel, fmode);
        }
        s2 = upd_f32(s2, s1, a_rel, b_rel, fmode);
    }
    st->s1 = s1; st->s2 = s2;
    return s2;
}

void run_crack(
    const float *in_interleaved, float *out_mono, size_t n_frames, size_t bs,
    const float *lp48_c, int n_lp48,
    const float *pre_c, int n_pre,
    const float *post_c, int n_post,
    const float *ell_c, int n_ell,
    int pre_pol, int pre_dly, int post_dly,
    float a_att, float b_att, float a_rel, float b_rel,
    double da_att, double db_att, double da_rel, double db_rel,
    int H, float th, float init_val, float floor_val,
    int fmode, int cmp_ge, int div_mode
) {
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

    AlcSt st_in  = {init_val, init_val, (double)init_val, (double)init_val, H};
    AlcSt st_out = {init_val, init_val, (double)init_val, (double)init_val, H};
    int phase = 0;
    float z_pre = 0.0f, z_post = 0.0f;

    for (size_t pos = 0; pos < n_frames; pos += bs) {
        size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        for (size_t i = 0; i < m; i++)
            b48a[i] = 0.5f * (in_interleaved[2*(pos+i)] + in_interleaved[2*(pos+i)+1]);
        cascade_proc(lp48, n_lp48, b48a, b48b, m);

        int n8 = 0, ph0 = phase;
        for (size_t i = 0; i < m; i++) {
            if (phase == 0) b8a[n8++] = b48a[i];
            if (++phase == 6) phase = 0;
        }
        if (n8 > 0) {
            for (int k = 0; k < n8; k++) {
                float y = b8a[k];
                float ei = alc_step(&st_in, y, a_att, b_att, a_rel, b_rel, da_att, db_att, da_rel, db_rel, H, th, fmode, cmp_ge);
                ei_buf[k] = ei;
                float d = (ei > floor_val) ? ei : floor_val;
                float u = (div_mode == 2) ? (y * (1.0f / d)) : (y / d);
                if (u > 1.2f) u = 1.2f;
                else if (u < -1.2f) u = -1.2f;
                b8a[k] = 0.8f * u;
            }
            vvtanhf(b8a, b8a, &n8);
            for (int k = 0; k < n8; k++) b8a[k] = 3.8f * b8a[k];

            cascade_proc(pre, n_pre, b8a, b8b, (size_t)n8);
            if (pre_pol < 0) for (int k = 0; k < n8; k++) b8a[k] = -b8a[k];
            if (pre_dly) for (int k = 0; k < n8; k++) { float v = b8a[k]; b8a[k] = z_pre; z_pre = v; }

            for (int k = 0; k < n8; k++) {
                float sp = b8a[k];
                float eo = alc_step(&st_out, sp, a_att, b_att, a_rel, b_rel, da_att, db_att, da_rel, db_rel, H, th, fmode, cmp_ge);
                float d = (eo > floor_val) ? eo : floor_val;
                b8a[k] = (div_mode == 2) ? (sp * (ei_buf[k] * (1.0f / d))) : (sp * (ei_buf[k] / d));
            }
            cascade_proc(post, n_post, b8a, b8b, (size_t)n8);
            if (post_dly) for (int k = 0; k < n8; k++) { float v = b8a[k]; b8a[k] = z_post; z_post = v; }
        }
        int ph = ph0, idx8 = 0;
        for (size_t i = 0; i < m; i++) {
            b48a[i] = (ph == 0) ? (6.0f * b8a[idx8++]) : 0.0f;
            if (++ph == 6) ph = 0;
        }
        cascade_proc(ell, n_ell, b48a, b48b, m);
        memcpy(out_mono + pos, b48a, m * sizeof(float));
    }
    free(b48a); free(b48b); free(b8a); free(b8b); free(ei_buf);
}
""")
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(C_SRC), "-framework", "Accelerate", "-lm", "-o", str(DYLIB)], check=True)
lib_cr = ctypes.CDLL(str(DYLIB))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_cr.run_crack.argtypes = [
    _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t,
    _f32p, ctypes.c_int, _f32p, ctypes.c_int, _f32p, ctypes.c_int, _f32p, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
]


def flat_f32(secs):
    a = array.array("f")
    for s in secs: a.extend(s)
    return a


def main():
    fc = 119.65323638916016; f_hi = 374.98126220703125
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    ell = [(f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in [sd[3], sd[2], sd[1]]] + [
        (f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))
    ]
    lp4_48 = butt_lp_exact(fc, 2) * 2
    hp8_2 = design_butt_hp_exact1(fc, 2, 8000.0)
    lp8_2 = design_butt_lp_exact1(f_hi, 2, 8000.0)
    fl4 = flat_f32(lp4_48); fpr4 = flat_f32(hp8_2 + hp8_2 + lp8_2); fpo4 = flat_f32(lp8_2); fel = flat_f32(ell)

    N = 48000
    s01 = array.array("f", [0.0] * (N * 2))
    s03 = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v1 = f32(0.1 * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
        v3 = f32(0.3 * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
        s01[2 * i] = v1; s01[2 * i + 1] = v1
        s03[2 * i] = v3; s03[2 * i + 1] = v3
    x_bas = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:96000 * 2]
    x_mus = oracle.read_f32(oracle.CAPTURES_DIR / "music_synth_v100_Poff" / "01_Norm.f32")[:96000 * 2]

    targets = {}
    for nm, sig in [("s0.1", s01), ("s0.3", s03), ("bass", x_bas), ("mus ", x_mus)]:
        oo = oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=48, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
        ]), 2)[0]
        targets[nm] = (sig, oo)

    ba_f = libm.expf(ctypes.c_float(-2.5)); aa_f = f32(1.0 - ba_f)
    br_f = libm.expf(ctypes.c_float(f32(-1.0 / 4000.0))); ar_f = f32(1.0 - br_f)
    dba = math.exp(-2.5); daa = 1.0 - dba
    dbr = math.exp(-1.0 / 4000.0); dar = 1.0 - dbr

    def run_t(x, fmode, cmp_ge=0, div_mode=2, aa=aa_f, ba=ba_f, ar=ar_f, br=br_f):
        n_fr = len(x) // 2
        out = array.array("f", [0.0]) * n_fr
        lib_cr.run_crack(
            (ctypes.c_float * len(x)).from_buffer(x), (ctypes.c_float * n_fr).from_buffer(out), n_fr, 48,
            (ctypes.c_float * len(fl4)).from_buffer(fl4), len(lp4_48),
            (ctypes.c_float * len(fpr4)).from_buffer(fpr4), len(hp8_2) * 2 + len(lp8_2),
            (ctypes.c_float * len(fpo4)).from_buffer(fpo4), len(lp8_2),
            (ctypes.c_float * len(fel)).from_buffer(fel), len(ell),
            1, 0, 0,
            aa, ba, ar, br, daa, dba, dar, dbr,
            4001, 0.9, 0.001, 0.05, fmode, cmp_ge, div_mode,
        )
        return out

    fnames = [
        "0: s + a*(x - s)",
        "1: fmaf(a, x-s, s)",
        "2: b*s + a*x",
        "3: fmaf(b, s, a*x)",
        "4: fmaf(a, x, b*s)",
        "5: x + b*(s - x)",
        "6: fmaf(b, s-x, x)",
        "7: x - b*(x - s)",
        "8: double s+a(x-s)",
        "9: double b*s+a*x",
    ]
    print("=== 1. Sweep ALL 10 1-pole formulas (f32_expf coeffs, p3=4,p5=4,p6=4, bs=48) ===")
    for fm in range(10):
        res = []
        for nm, (sig, oo) in targets.items():
            st = oracle.compare_f32(oo, run_t(sig, fm))
            res.append(f"{nm}:{st['snr_db']:6.2f}")
        print(f"  {fnames[fm]:20s} | " + " | ".join(res))

    print("\n=== 2. Sweep cmp_ge (0..7) on mode 0, 3, 5, 6 ===")
    for fm in [0, 3, 5, 6]:
        for cg in [0, 1, 2, 3, 4, 7]:
            res = []
            for nm, (sig, oo) in targets.items():
                st = oracle.compare_f32(oo, run_t(sig, fm, cmp_ge=cg))
                res.append(f"{nm}:{st['snr_db']:6.2f}")
            print(f"  fm={fm} cmp_ge={cg} | " + " | ".join(res))

    # 3. ALSO test ±2 ULP perturbations of a_att / b_att (with b = 1 - a)!
    print("\n=== 3. Sweep ±3 ULP on b_att = expf(-2.5f) (fm=0 and fm=5) ===")
    def step_ulp(x, d):
        i = struct.unpack("<i", struct.pack("<f", f32(x)))[0]
        return struct.unpack("<f", struct.pack("<i", i + d))[0]
    for fm in [0, 5]:
        for db in range(-3, 4):
            ba = step_ulp(ba_f, db); aa = f32(1.0 - ba)
            res = []
            for nm, (sig, oo) in targets.items():
                st = oracle.compare_f32(oo, run_t(sig, fm, aa=aa, ba=ba))
                res.append(f"{nm}:{st['snr_db']:6.2f}")
            print(f"  fm={fm} db_att={db:+2d} | " + " | ".join(res))


if __name__ == "__main__":
    main()
