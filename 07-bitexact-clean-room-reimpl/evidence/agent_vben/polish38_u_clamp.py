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

# Patch alc_sm_probe.c to accept u_clamp AND also test env_in / env_out variants!
C_SRC = SCRATCH / "alc_clamp_probe.c"
DYLIB = SCRATCH / "libalc_clamp_probe.dylib"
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

typedef struct { float s1, s2; int hold; } AlcSt;

static inline float alc_step(AlcSt *st, float x, float a_att, float a_rel, int H, float th) {
    float ax = fabsf(x);
    float s1 = st->s1, s2 = st->s2;
    float s1_old = s1;
    if (ax > s1) {
        s1 = s1 + a_att * (ax - s1);
        float a2 = (s1_old > s2) ? a_att : a_rel;
        s2 = s2 + a2 * (s1 - s2);
        st->hold = H;
    } else {
        if (st->hold > 0) {
            if (ax > th * s1) st->hold = H;
            else st->hold--;
        } else {
            s1 = s1 + a_rel * (ax - s1);
        }
        s2 = s2 + a_rel * (s1 - s2);
    }
    st->s1 = s1; st->s2 = s2;
    return s2;
}

/* trace_mode: if trace_out != NULL, writes (y, ei, u, sp, eo) for first trace_len 8k samples */
void run_clamp(
    const float *in_interleaved, float *out_mono, size_t n_frames, size_t bs,
    const float *lp48_c, int n_lp48,
    const float *pre_c, int n_pre,
    const float *post_c, int n_post,
    const float *ell_c, int n_ell,
    int pre_pol, int pre_dly, int post_dly,
    float a_att, float a_rel, int H, float th, float init_val, float floor_val,
    float u_clamp, int gain_clamp_mode,
    float *trace_out, int trace_len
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
    float *y_tmp = (float *)malloc(max8 * sizeof(float));
    float *u_tmp = (float *)malloc(max8 * sizeof(float));

    AlcSt st_in = {init_val, init_val, H};
    AlcSt st_out = {init_val, init_val, H};
    int phase = 0, total8 = 0;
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
                y_tmp[k] = y;
                float ei = alc_step(&st_in, y, a_att, a_rel, H, th);
                ei_buf[k] = ei;
                float d = (ei > floor_val) ? ei : floor_val;
                float u = y * (1.0f / d);
                if (u_clamp > 0.0f) {
                    if (u > u_clamp) u = u_clamp;
                    else if (u < -u_clamp) u = -u_clamp;
                }
                u_tmp[k] = u;
                b8a[k] = 0.8f * u;
            }
            vvtanhf(b8a, b8a, &n8);
            for (int k = 0; k < n8; k++) b8a[k] = 3.8f * b8a[k];

            cascade_proc(pre, n_pre, b8a, b8b, (size_t)n8);
            if (pre_pol < 0) for (int k = 0; k < n8; k++) b8a[k] = -b8a[k];
            if (pre_dly) for (int k = 0; k < n8; k++) { float v = b8a[k]; b8a[k] = z_pre; z_pre = v; }

            for (int k = 0; k < n8; k++) {
                float sp = b8a[k];
                float eo = alc_step(&st_out, sp, a_att, a_rel, H, th);
                if (trace_out && (total8 + k) < trace_len) {
                    int idx = (total8 + k) * 5;
                    trace_out[idx+0] = y_tmp[k];
                    trace_out[idx+1] = ei_buf[k];
                    trace_out[idx+2] = u_tmp[k];
                    trace_out[idx+3] = sp;
                    trace_out[idx+4] = eo;
                }
                float d = (eo > floor_val) ? eo : floor_val;
                float g;
                if (gain_clamp_mode == 1) {
                    /* Clamp numerator ei to floor_val too? */
                    float ei_c = (ei_buf[k] > floor_val) ? ei_buf[k] : floor_val;
                    g = ei_c * (1.0f / d);
                } else if (gain_clamp_mode == 2) {
                    /* Clamp gain g <= 1.2? */
                    g = ei_buf[k] * (1.0f / d);
                    if (g > 1.2f) g = 1.2f;
                } else {
                    g = ei_buf[k] * (1.0f / d);
                }
                b8a[k] = sp * g;
            }
            cascade_proc(post, n_post, b8a, b8b, (size_t)n8);
            if (post_dly) for (int k = 0; k < n8; k++) { float v = b8a[k]; b8a[k] = z_post; z_post = v; }
            total8 += n8;
        }
        int ph = ph0, idx8 = 0;
        for (size_t i = 0; i < m; i++) {
            b48a[i] = (ph == 0) ? (6.0f * b8a[idx8++]) : 0.0f;
            if (++ph == 6) ph = 0;
        }
        cascade_proc(ell, n_ell, b48a, b48b, m);
        memcpy(out_mono + pos, b48a, m * sizeof(float));
    }
    free(b48a); free(b48b); free(b8a); free(b8b); free(ei_buf); free(y_tmp); free(u_tmp);
}
""")
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(C_SRC), "-framework", "Accelerate", "-lm", "-o", str(DYLIB)], check=True)
lib_cl = ctypes.CDLL(str(DYLIB))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_cl.run_clamp.argtypes = [
    _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t,
    _f32p, ctypes.c_int, _f32p, ctypes.c_int, _f32p, ctypes.c_int, _f32p, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_float, ctypes.c_int,
    _f32p, ctypes.c_int,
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
    ba_f = libm.expf(ctypes.c_float(-2.5)); aa_f = f32(1.0 - ba_f)
    br_f = libm.expf(ctypes.c_float(f32(-1.0 / 4000.0))); ar_f = f32(1.0 - br_f)

    fl = flat_f32(lp4_48); fpr = flat_f32(hp8_2 + hp8_2 + lp8_2); fpo = flat_f32(lp8_2); fel = flat_f32(ell)

    N = 48000
    def make_sine(amp):
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = f32(amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
            s[2 * i] = v; s[2 * i + 1] = v
        return s

    s01 = make_sine(0.1); s03 = make_sine(0.3)
    oo01 = oracle.deinterleave(oracle.run_box("VirtBass", s01, block_size=48, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
    ]), 2)[0]
    oo03 = oracle.deinterleave(oracle.run_box("VirtBass", s03, block_size=48, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
    ]), 2)[0]
    x_bas = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:96000 * 2]
    oo_bas = oracle.deinterleave(oracle.run_box("VirtBass", x_bas, block_size=48, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
    ]), 2)[0]

    def eval_cl(x, u_clamp, gmode=0, tr_len=0):
        n_fr = len(x) // 2
        out = array.array("f", [0.0]) * n_fr
        tr = array.array("f", [0.0]) * (tr_len * 5) if tr_len > 0 else None
        lib_cl.run_clamp(
            (ctypes.c_float * len(x)).from_buffer(x), (ctypes.c_float * n_fr).from_buffer(out), n_fr, 48,
            (ctypes.c_float * len(fl)).from_buffer(fl), len(lp4_48),
            (ctypes.c_float * len(fpr)).from_buffer(fpr), len(hp8_2) * 2 + len(lp8_2),
            (ctypes.c_float * len(fpo)).from_buffer(fpo), len(lp8_2),
            (ctypes.c_float * len(fel)).from_buffer(fel), len(ell),
            1, 0, 0,
            aa_f, ar_f, 4001, 0.9, 0.001, 0.05,
            u_clamp, gmode,
            (ctypes.c_float * len(tr)).from_buffer(tr) if tr else None, tr_len,
        )
        return out, tr

    print("=== 1. Sweep u_clamp on 60Hz(0.1), 60Hz(0.3), bass_sines (p3=4,p5=4,p6=4, bs=48) ===")
    for uc in [1.0, 1.1, 1.15, 1.18, 1.19, 1.2, 1.21, 1.22, 1.25, 1.3, 1.5, 2.0, 5.0, 0.0]:
        s1 = oracle.compare_f32(oo01, eval_cl(s01, uc)[0])["snr_db"]
        s3 = oracle.compare_f32(oo03, eval_cl(s03, uc)[0])["snr_db"]
        sb = oracle.compare_f32(oo_bas, eval_cl(x_bas, uc)[0])["snr_db"]
        print(f"  u_clamp={uc:5.2f} (0=off): 60Hz(0.1)={s1:6.2f} | 60Hz(0.3)={s3:6.2f} | bass={sb:6.2f} dB")

    # 2. Inspect trace of (y, ei, u, sp, eo) for amp=0.1 and amp=0.3 around k=0..120 (0..15ms) and k=3990..4050 (~500ms)!
    print("\n=== 2. Trace of amp=0.1 and amp=0.3 (u_clamp=1.2) ===")
    for nm, x, oo in [("amp=0.1", s01, oo01), ("amp=0.3", s03, oo03)]:
        pred, tr = eval_cl(x, 1.2, tr_len=4100)
        tr_np = np.array(tr, dtype=np.float64).reshape(-1, 5)
        print(f"  {nm}: max|y|={np.max(np.abs(tr_np[:,0])):.5f}, max|u|={np.max(np.abs(tr_np[:,2])):.5f}, max(ei)={np.max(tr_np[:,1]):.5f}, max(eo)={np.max(tr_np[:,4]):.5f}")
        # Find where |u| == 1.2 (clamped)!
        clamped = np.where(np.abs(tr_np[:, 2]) >= 1.1999)[0]
        print(f"    clamped k count = {len(clamped)}, first 10 = {clamped[:10].tolist()}")
        # Print peak of eo in [0..500] vs [500..4000] vs [4000..4100]
        print(f"    eo[50]={tr_np[50,4]:.6f} eo[200]={tr_np[200,4]:.6f} eo[1000]={tr_np[1000,4]:.6f} eo[4000]={tr_np[4000,4]:.6f} eo[4050]={tr_np[4050,4]:.6f}")
        print(f"    ei[50]={tr_np[50,1]:.6f} ei[200]={tr_np[200,1]:.6f} ei[1000]={tr_np[1000,1]:.6f} ei[4000]={tr_np[4000,1]:.6f} ei[4050]={tr_np[4050,1]:.6f}")
        # Compare max|sp| in [0..200] vs [1000..2000]
        print(f"    max|sp| in [0..200]={np.max(np.abs(tr_np[:200,3])):.6f}, in [1000..2000]={np.max(np.abs(tr_np[1000:2000,3])):.6f}, ratio={np.max(np.abs(tr_np[1000:2000,3]))/np.max(np.abs(tr_np[:200,3])):.6f}")


if __name__ == "__main__":
    main()
