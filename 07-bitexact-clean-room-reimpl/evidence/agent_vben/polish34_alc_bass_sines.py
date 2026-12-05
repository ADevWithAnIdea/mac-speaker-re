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

# Build a C probe to test EVERY ALC state-machine nuance on bass_sines, music_synth, speech, system_sounds!
C_SRC = SCRATCH / "alc_sm_probe.c"
DYLIB = SCRATCH / "libalc_sm_probe.dylib"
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

/* sm_mode:
 *   0: current (s2 attacks only when ax>s1 && s1_old>s2)
 *   1: s2 attacks whenever s1_new > s2 (even in else branch!)
 *   2: s2 attacks whenever s1_old > s2 (even in else branch!)
 *   3: s2 attacks whenever ax > s1 && s1_new > s2
 *   4: s2 attacks whenever s1_new > s2, AND s2 uses s1_old as input
 *   5: s1_hold: hold resets on ax >= th*s1 (no else branch difference), s2 attacks whenever s1_new > s2
 *   6: s2 attacks when s1_new > s2 ONLY when hold > 0 (or ax > s1), releases otherwise
 *   7: s1 updated with attack/release, then INDEPENDENT s2 peak detector (if s1 > s2 attack else release!)
 */
static inline float alc_step(
    AlcSt *st, float x,
    float a_att, float b_att, float a_rel, float b_rel,
    int H, float th, int sm_mode
) {
    float ax = fabsf(x);
    float s1 = st->s1, s2 = st->s2;
    float s1_old = s1;
    int attacked = (ax > s1);
    if (attacked) {
        s1 = s1 + a_att * (ax - s1);
        st->hold = H;
    } else {
        if (st->hold > 0) {
            if (ax > th * s1) st->hold = H;
            else st->hold--;
        } else {
            s1 = s1 + a_rel * (ax - s1);
        }
    }
    float a2;
    if (sm_mode == 0) {
        a2 = (attacked && (s1_old > s2)) ? a_att : a_rel;
        s2 = s2 + a2 * (s1 - s2);
    } else if (sm_mode == 1) {
        a2 = (s1 > s2) ? a_att : a_rel;
        s2 = s2 + a2 * (s1 - s2);
    } else if (sm_mode == 2) {
        a2 = (s1_old > s2) ? a_att : a_rel;
        s2 = s2 + a2 * (s1 - s2);
    } else if (sm_mode == 3) {
        a2 = (attacked && (s1 > s2)) ? a_att : a_rel;
        s2 = s2 + a2 * (s1 - s2);
    } else if (sm_mode == 4) {
        a2 = (s1 > s2) ? a_att : a_rel;
        s2 = s2 + a2 * (s1_old - s2);
    } else if (sm_mode == 5) {
        /* 2-stage with fma(b, s, a*x) and independent s1 > s2 */
        float b2 = (s1 > s2) ? b_att : b_rel;
        a2 = (s1 > s2) ? a_att : a_rel;
        s2 = fmaf(b2, s2, a2 * s1);
    } else if (sm_mode == 6) {
        /* What if s2 ALWAYS uses a_rel (smooths s1)? */
        s2 = s2 + a_rel * (s1 - s2);
    } else if (sm_mode == 7) {
        /* What if s2 uses a_att on ax > s1 unconditionally? */
        a2 = attacked ? a_att : a_rel;
        s2 = s2 + a2 * (s1 - s2);
    }
    st->s1 = s1; st->s2 = s2;
    return s2;
}

void run_sm(
    const float *in_interleaved, float *out_mono, size_t n_frames, size_t bs,
    const float *lp48_c, int n_lp48,
    const float *pre_c, int n_pre,
    const float *post_c, int n_post,
    const float *ell_c, int n_ell,
    float a_att, float b_att, float a_rel, float b_rel,
    int H, float th, float init_val, float floor_val,
    int sm_mode, int div_mode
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

    AlcSt st_in = {init_val, init_val, H};
    AlcSt st_out = {init_val, init_val, H};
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
                float ei = alc_step(&st_in, y, a_att, b_att, a_rel, b_rel, H, th, sm_mode);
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
            for (int k = 0; k < n8; k++) { float v = -b8a[k]; b8a[k] = z_pre; z_pre = v; }

            for (int k = 0; k < n8; k++) {
                float sp = b8a[k];
                float eo = alc_step(&st_out, sp, a_att, b_att, a_rel, b_rel, H, th, sm_mode);
                float d = (eo > floor_val) ? eo : floor_val;
                b8a[k] = (div_mode == 2) ? (sp * (ei_buf[k] * (1.0f / d))) : (sp * (ei_buf[k] / d));
            }
            cascade_proc(post, n_post, b8a, b8b, (size_t)n8);
            for (int k = 0; k < n8; k++) { float v = b8a[k]; b8a[k] = z_post; z_post = v; }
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
lib_sm = ctypes.CDLL(str(DYLIB))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_sm.run_sm.argtypes = [
    _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t,
    _f32p, ctypes.c_int, _f32p, ctypes.c_int, _f32p, ctypes.c_int, _f32p, ctypes.c_int,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_int, ctypes.c_int,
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
    lp8_48 = butt_lp_exact(fc, 4) * 2
    hp8 = design_butt_hp_exact1(fc, 3, 8000.0, exact_1st=True)
    lp8 = design_butt_lp_exact1(f_hi, 3, 8000.0, exact_1st=True)
    k_hp = math.tan(math.pi * fc / 8000.0); a1_hp = f32((k_hp - 1.0) / (k_hp + 1.0)); b0_hp = f32(f32(1.0 - a1_hp) * 0.5)
    k_lp = math.tan(math.pi * f_hi / 8000.0); a1_lp = f32((k_lp - 1.0) / (k_lp + 1.0)); b0_lp = f32(f32(1.0 + a1_lp) * 0.5)
    hp8[1] = (b0_hp, f32(-b0_hp), f32(0.0), a1_hp, f32(0.0))
    lp8[1] = (b0_lp, b0_lp, f32(0.0), a1_lp, f32(0.0))
    pre = hp8 + hp8 + lp8; post = lp8

    fl = flat_f32(lp8_48); fpr = flat_f32(pre); fpo = flat_f32(post); fel = flat_f32(ell)

    caps = {}
    for cap in ("system_sounds_v100_Poff", "speech_v100_Poff", "music_synth_v100_Poff", "bass_sines_v100_Poff"):
        x = oracle.read_f32(oracle.CAPTURES_DIR / cap / "01_Norm.f32")[:96000 * 2]
        oo = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)]), 2)[0]
        caps[cap[:5]] = (x, oo)

    ba_f = libm.expf(ctypes.c_float(-2.5)); aa_f = f32(1.0 - ba_f)
    br_f = libm.expf(ctypes.c_float(f32(-1.0 / 4000.0))); ar_f = f32(1.0 - br_f)

    def run_one(x, sm_mode, div_mode=2, th=0.9, H=4001):
        n_fr = len(x) // 2
        out = array.array("f", [0.0]) * n_fr
        lib_sm.run_sm(
            (ctypes.c_float * len(x)).from_buffer(x), (ctypes.c_float * n_fr).from_buffer(out), n_fr, 512,
            (ctypes.c_float * len(fl)).from_buffer(fl), len(lp8_48),
            (ctypes.c_float * len(fpr)).from_buffer(fpr), len(pre),
            (ctypes.c_float * len(fpo)).from_buffer(fpo), len(post),
            (ctypes.c_float * len(fel)).from_buffer(fel), len(ell),
            aa_f, ba_f, ar_f, br_f, H, th, 0.001, 0.05, sm_mode, div_mode,
        )
        return out

    print("=== 1. Sweep ALC state-machine modes (sm_mode 0..7) on 4 captures ===")
    names = [
        "0: curr(att && s1_old>s2)",
        "1: always(s1_new>s2)",
        "2: always(s1_old>s2)",
        "3: att && s1_new>s2",
        "4: always(s1_new>s2) on s1_old",
        "5: fma(b,s,a*x) always(s1>s2)",
        "6: s2 always a_rel",
        "7: s2 attacks iff ax>s1",
    ]
    for m in range(8):
        res = []
        for cn, (x, oo) in caps.items():
            pred = run_one(x, m, div_mode=2)
            res.append(f"{cn}:{oracle.compare_f32(oo, pred)['snr_db']:6.2f}")
        print(f"  {names[m]:30s} | " + " | ".join(res))

    # 2. Inspect WHERE the error happens in bass_sines (in 0.1s = 4800-frame windows!) for mode 0!
    print("\n=== 2. Time-windowed error profile on bass_sines (2.0s, 20 x 0.1s windows, sm_mode=0) ===")
    xb, oob = caps["bass_"]
    pb = run_one(xb, 0, div_mode=2)
    oob_np = np.array(oob, dtype=np.float64); pb_np = np.array(pb, dtype=np.float64)
    for w in range(20):
        a, b = w * 4800, (w + 1) * 4800
        sig_rms = np.sqrt(np.mean(oob_np[a:b]**2))
        err_rms = np.sqrt(np.mean((oob_np[a:b] - pb_np[a:b])**2))
        snr = 20 * np.log10(sig_rms / max(err_rms, 1e-15))
        print(f"  t=[{w*0.1:4.1f},{(w+1)*0.1:4.1f}s]: sig_rms={sig_rms:.3e} err_rms={err_rms:.3e} snr={snr:6.2f} dB max_err={np.max(np.abs(oob_np[a:b]-pb_np[a:b])):.3e}")


if __name__ == "__main__":
    main()
