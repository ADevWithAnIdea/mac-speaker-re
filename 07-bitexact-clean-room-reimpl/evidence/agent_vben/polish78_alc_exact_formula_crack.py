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
from stages.stage02_virtbass import (
    design_butt_lp_f32, design_butt_hp_f32, design_elliptic_ai_f32
)

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")

C_SRC = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void run_bqm1(const double *c5m, int M, const float *x, float *y, size_t n, size_t bs) {
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(c5m, (vDSP_Length)M, 1);
    size_t pos = 0;
    while (pos < n) {
        size_t ch = (n - pos < bs) ? (n - pos) : bs;
        const float *ip[1] = { x + pos };
        float *op[1] = { y + pos };
        vDSP_biquadm(s, ip, 1, op, 1, (vDSP_Length)ch);
        pos += ch;
    }
    vDSP_biquadm_DestroySetup(s);
}

static inline float update_1p(float s, float x, float a, float b, int fmode) {
    switch (fmode) {
        case 0: return s + a * (x - s);
        case 1: return fmaf(a, x - s, s);
        case 2: return b * s + a * x;
        case 3: return fmaf(b, s, a * x);
        case 4: return fmaf(a, x, b * s);
        case 5: return x + b * (s - x);
        case 6: return fmaf(b, s - x, x);
        case 7: return x - b * (x - s);
        case 8: return fmaf(-b, x - s, x);
        case 9: return (float)((double)s + (double)a * ((double)x - (double)s));
        case 10: return (float)((double)b * (double)s + (double)a * (double)x);
        default: return s + a * (x - s);
    }
}

typedef struct {
    float s1, s2;
    int hold;
    float a_att, b_att, a_rel, b_rel;
    int hold_n;
    float thresh;
    int fmode1, fmode2;
    int c2_mode; // 0: s1_old > s2, 1: s1_new > s2, 2: always att on ax>s1, 3: ax > s2
    int s1_rel_zero; // 0: decay toward ax, 1: decay toward 0 (b_rel * s1)
} EnvCfg;

static inline float env_step(EnvCfg *e, float x) {
    float ax = fabsf(x);
    float s1_old = e->s1;
    if (ax > e->s1) {
        e->s1 = update_1p(e->s1, ax, e->a_att, e->b_att, e->fmode1);
        int use_att;
        if (e->c2_mode == 0) use_att = (s1_old > e->s2);
        else if (e->c2_mode == 1) use_att = (e->s1 > e->s2);
        else if (e->c2_mode == 2) use_att = 1;
        else use_att = (ax > e->s2);
        float a2 = use_att ? e->a_att : e->a_rel;
        float b2 = use_att ? e->b_att : e->b_rel;
        e->s2 = update_1p(e->s2, e->s1, a2, b2, e->fmode2);
        e->hold = e->hold_n;
    } else {
        if (e->hold > 0) {
            if (ax > e->thresh * e->s1) {
                e->hold = e->hold_n;
            } else {
                e->hold--;
            }
        } else {
            if (e->s1_rel_zero) {
                e->s1 = e->b_rel * e->s1;
            } else {
                e->s1 = update_1p(e->s1, ax, e->a_rel, e->b_rel, e->fmode1);
            }
        }
        e->s2 = update_1p(e->s2, e->s1, e->a_rel, e->b_rel, e->fmode2);
    }
    return e->s2;
}

void run_m3_variant(
    const float *y8, size_t n8,
    const int *chunks8, size_t n_chunks,
    const double *c_pre, int m_pre,
    const double *c_post, int m_post,
    const double *c_ai, int m_ai,
    size_t n48, size_t bs48,
    float a_att, float b_att, float a_rel, float b_rel,
    int hold_n, float thresh,
    int fmode1, int fmode2, int c2_mode, int s1_rel_zero,
    int div_mode, // 0: y*(1/d), 1: y/d
    float *out48
) {
    EnvCfg ein = { 0.001f, 0.001f, hold_n, a_att, b_att, a_rel, b_rel, hold_n, thresh, fmode1, fmode2, c2_mode, s1_rel_zero };
    EnvCfg eout = { 0.001f, 0.001f, hold_n, a_att, b_att, a_rel, b_rel, hold_n, thresh, fmode1, fmode2, c2_mode, s1_rel_zero };

    float *u8 = (float *)malloc(n8 * sizeof(float));
    float *ei8 = (float *)malloc(n8 * sizeof(float));
    float *pre8 = (float *)malloc(n8 * sizeof(float));
    float *sg8 = (float *)malloc(n8 * sizeof(float));
    float *wet8 = (float *)malloc(n8 * sizeof(float));

    vDSP_biquadm_Setup s_pre = vDSP_biquadm_CreateSetup(c_pre, (vDSP_Length)m_pre, 1);
    vDSP_biquadm_Setup s_post = vDSP_biquadm_CreateSetup(c_post, (vDSP_Length)m_post, 1);

    float z_pre = 0.0f, z_post = 0.0f;
    size_t k0 = 0;
    for (size_t c = 0; c < n_chunks; c++) {
        size_t ch = (size_t)chunks8[c];
        if (ch == 0) continue;
        for (size_t i = 0; i < ch; i++) {
            float y = y8[k0 + i];
            float ei = env_step(&ein, y);
            ei8[k0 + i] = ei;
            float d = (ei > 0.05f) ? ei : 0.05f;
            float u = (div_mode == 0) ? (y * (1.0f / d)) : (y / d);
            if (u > 1.2f) u = 1.2f;
            else if (u < -1.2f) u = -1.2f;
            u8[k0 + i] = 0.8f * u;
        }
        int cnt = (int)ch;
        vvtanhf(u8 + k0, u8 + k0, &cnt);
        for (size_t i = 0; i < ch; i++) u8[k0 + i] *= 3.8f;

        const float *ip[1] = { u8 + k0 };
        float *op[1] = { pre8 + k0 };
        vDSP_biquadm(s_pre, ip, 1, op, 1, (vDSP_Length)ch);

        // odd_p6=1, wet_pol=-1
        for (size_t i = 0; i < ch; i++) {
            float cur = -pre8[k0 + i];
            pre8[k0 + i] = z_pre;
            z_pre = cur;
        }
        for (size_t i = 0; i < ch; i++) {
            float sp = pre8[k0 + i];
            float eo = env_step(&eout, sp);
            float d = (eo > 0.05f) ? eo : 0.05f;
            float g = ei8[k0 + i] / d;
            sg8[k0 + i] = sp * g;
        }
        const float *ip2[1] = { sg8 + k0 };
        float *op2[1] = { wet8 + k0 };
        vDSP_biquadm(s_post, ip2, 1, op2, 1, (vDSP_Length)ch);
        // odd_p5=1
        for (size_t i = 0; i < ch; i++) {
            float cur = wet8[k0 + i];
            wet8[k0 + i] = z_post;
            z_post = cur;
        }
        k0 += ch;
    }

    float *up = (float *)calloc(n48, sizeof(float));
    for (size_t i = 0; i < n8; i++) up[i * 6] = 6.0f * wet8[i];
    run_bqm1(c_ai, m_ai, up, out48, n48, bs48);

    vDSP_biquadm_DestroySetup(s_pre);
    vDSP_biquadm_DestroySetup(s_post);
    free(u8); free(ei8); free(pre8); free(sg8); free(wet8); free(up);
}
"""

c_file = SCRATCH / "alc_crack78.c"
so_file = SCRATCH / "libalc_crack78.dylib"
c_file.write_text(C_SRC)
subprocess.run([
    "clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared",
    str(c_file), "-framework", "Accelerate", "-lm", "-o", str(so_file)
], check=True)

lib = ctypes.CDLL(str(so_file))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
_i32p = ctypes.POINTER(ctypes.c_int)
lib.run_m3_variant.argtypes = [
    _f32p, ctypes.c_size_t,
    _i32p, ctypes.c_size_t,
    _f64p, ctypes.c_int,
    _f64p, ctypes.c_int,
    _f64p, ctypes.c_int,
    ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_int, ctypes.c_float,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int,
    _f32p,
]

lib_v = ctypes.CDLL(str(SCRATCH / "libvdsp_bq1_test.dylib"))
lib_v.run_vdsp_biquadm1.argtypes = [_f64p, ctypes.c_int, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def pack_f64(sos):
    flat = []
    for s in sos:
        for v in s:
            flat.append(float(f32(v)))
    return (ctypes.c_double * len(flat))(*flat), len(sos)


def snr_db(a, b):
    e = np.sum((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if e == 0 else 10.0 * math.log10(np.sum(b.astype(np.float64) ** 2) / e)


def hex_to_f32(h):
    return struct.unpack("<f", struct.pack("<I", h))[0]


def main():
    sr = 48000.0
    sr8 = 8000.0
    N = 24000
    t = np.arange(N, dtype=np.float64) / sr
    fc = 119.65323638916016
    f_hi = 374.98126220703125

    lp8_c, lp8_m = pack_f64(design_butt_lp_f32(fc, 4, sr) * 2)
    pre_c, pre_m = pack_f64(design_butt_hp_f32(fc, 3, sr8) * 2 + design_butt_lp_f32(f_hi, 3, sr8))
    post_c, post_m = pack_f64(design_butt_lp_f32(f_hi, 3, sr8))
    ai_c, ai_m = pack_f64(design_elliptic_ai_f32())

    # Precompute oracle + y8 + chunks8 for 8 hard cases!
    cases = []
    for amp in [0.200, 0.202, 0.299, 0.300]:
        x = array.array("f", [f32(amp * math.sin(2.0 * math.pi * 60.0 * ti)) for ti in t])
        inter = array.array("f", [0.0] * (2 * N))
        for i in range(N): inter[2*i] = x[i]; inter[2*i+1] = x[i]
        for bs in [1, 512]:
            ora = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=bs, overrides=[
                ("VirtBass", 1, 3.0),
            ]), 2)[0], dtype=np.float32)
            # Run LP8
            yl = array.array("f", [0.0] * N)
            lib_v.run_vdsp_biquadm1(lp8_c, lp8_m, (ctypes.c_float * N).from_buffer(x), (ctypes.c_float * N).from_buffer(yl), N, bs)
            y8 = array.array("f", [yl[i] for i in range(0, N, 6)])
            # Compute chunks8
            chunks = []
            ph = 0
            pos = 0
            while pos < N:
                ch = min(bs, N - pos)
                cnt = 0
                for _ in range(ch):
                    if ph == 0: cnt += 1
                    ph += 1
                    if ph == 6: ph = 0
                chunks.append(cnt)
                pos += ch
            cases.append((amp, bs, y8, (ctypes.c_int * len(chunks))(*chunks), len(chunks), ora))

    def eval_cfg(a_att, b_att, a_rel, b_rel, f1=0, f2=0, c2m=0, s1z=0, hold_n=4001, div_mode=0):
        snrs = []
        for amp, bs, y8, ch_arr, nch, ora in cases:
            out = array.array("f", [0.0] * N)
            lib.run_m3_variant(
                (ctypes.c_float * len(y8)).from_buffer(y8), len(y8),
                ch_arr, nch,
                pre_c, pre_m, post_c, post_m, ai_c, ai_m,
                N, bs,
                a_att, b_att, a_rel, b_rel,
                hold_n, 0.9,
                f1, f2, c2m, s1z, div_mode,
                (ctypes.c_float * N).from_buffer(out),
            )
            snrs.append(snr_db(np.frombuffer(out, dtype=np.float32), ora))
        return snrs

    # Base coeffs
    b_att_f = libm.expf(ctypes.c_float(-2.5))
    a_att_f = f32(1.0 - b_att_f)
    b_rel_f = libm.expf(ctypes.c_float(f32(-1.0 / f32(0.5 * sr8))))
    a_rel_f = f32(1.0 - b_rel_f)

    hdr = " ".join(f"{a:.3f}/{b:<3d}" for a, b, *_ in cases)
    print(f"Cases: {hdr}")

    print("\n=== 1. Sweep fmode (0..10) ===")
    fnames = ["s+a*(x-s)", "fma(a,x-s,s)", "b*s+a*x", "fma(b,s,a*x)", "fma(a,x,b*s)",
              "x+b*(s-x)", "fma(b,s-x,x)", "x-b*(x-s)", "fma(-b,x-s,x)", "f64_s+a", "f64_bs+ax"]
    for fm in range(11):
        snrs = eval_cfg(a_att_f, b_att_f, a_rel_f, b_rel_f, f1=fm, f2=fm)
        print(f"  fm={fm:2d} ({fnames[fm]:13s}) | min={min(snrs):6.2f} mean={np.mean(snrs):6.2f} | " + " ".join(f"{v:6.2f}" for v in snrs))

    print("\n=== 2. Sweep c2_mode (0..3), hold_n (4000, 4001), div_mode (0, 1) ===")
    for c2m in range(4):
        snrs = eval_cfg(a_att_f, b_att_f, a_rel_f, b_rel_f, c2m=c2m)
        print(f"  c2_mode={c2m}            | min={min(snrs):6.2f} mean={np.mean(snrs):6.2f} | " + " ".join(f"{v:6.2f}" for v in snrs))

    print("\n=== 3. Sweep a_att (+-8 ULPs around 0x3f6afc7a) with fmode=0 and fmode=5/2 ===")
    base_aa = struct.unpack("<I", struct.pack("<f", a_att_f))[0]
    base_ba = struct.unpack("<I", struct.pack("<f", b_att_f))[0]
    for da in range(-6, 7):
        aa = hex_to_f32(base_aa + da)
        ba = f32(1.0 - aa)
        snrs = eval_cfg(aa, ba, a_rel_f, b_rel_f, f1=0, f2=0)
        print(f"  a_att {da:+2d} (0x{base_aa+da:08x}) | min={min(snrs):6.2f} mean={np.mean(snrs):6.2f} | " + " ".join(f"{v:6.2f}" for v in snrs))

    print("\n=== 4. Sweep b_att (+-6 ULPs around 0x3da81c36) with fmode=2 (b*s+a*x) and fmode=5 (x+b*(s-x)) ===")
    for fm in [2, 3, 4, 5, 6]:
        best = (-1, 0, [])
        for db in range(-6, 7):
            ba = hex_to_f32(base_ba + db)
            aa = f32(1.0 - ba)
            snrs = eval_cfg(aa, ba, a_rel_f, b_rel_f, f1=fm, f2=fm)
            if np.mean(snrs) > best[0]:
                best = (np.mean(snrs), db, snrs)
        print(f"  fm={fm} ({fnames[fm]:13s}) best db={best[1]:+2d} | min={min(best[2]):6.2f} mean={best[0]:6.2f} | " + " ".join(f"{v:6.2f}" for v in best[2]))

    print("\n=== 5. Sweep a_rel around 0x39830e3d (f64), 0x39831000 (1-expf), 0x3983126f (1/4000) ===")
    for label, ar_hex in [
        ("f64 1-exp(-1/4000)", 0x39830e3d),
        ("0x39830e3e",         0x39830e3e),
        ("0x39830f00",         0x39830f00),
        ("1-expf(-1/4000)-2",  0x39830ffe),
        ("1-expf(-1/4000)-1",  0x39830fff),
        ("1-expf(-1/4000)",    0x39831000),
        ("1-expf(-1/4000)+1",  0x39831001),
        ("1-expf(-1/4000)+2",  0x39831002),
        ("1/4000 (0x3983126f)",0x3983126f),
    ]:
        ar = hex_to_f32(ar_hex)
        br = f32(1.0 - ar)
        snrs = eval_cfg(a_att_f, b_att_f, ar, br, f1=0, f2=0)
        print(f"  {label:20s} | min={min(snrs):6.2f} mean={np.mean(snrs):6.2f} | " + " ".join(f"{v:6.2f}" for v in snrs))


if __name__ == "__main__":
    main()
