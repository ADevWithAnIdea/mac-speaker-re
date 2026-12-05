import array
import ctypes
import itertools
import math
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex
from polish93_hai_fullband_tf import run_vdsp, snr_db

C_SRC = r"""
#include <stdint.h>
#include <string.h>
#include <math.h>
static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// Search all (d0, d1, d2, d3) in [-R, R]^4 around b0[0..3] (already ordered in perm!)
// mode: 0=pre6 (up0*c0*c1*c2*c3), 1=post6 (yl0*c0*c1*c2*c3*6), 2=fold6 (yl0*c0*c1*c2*c3)
void search_4mul(const float *yl0, const float *up0, const uint32_t *h_ora, int N,
                 const uint32_t *base4, int R, int mode, double target_prod,
                 int *best_cnt, int *best_d) {
    int bc = -1;
    int bd[4] = {0,0,0,0};
    double tol = target_prod * 2e-7; // +-3 ULP of product!
    for (int d0 = -R; d0 <= R; d0++) {
        float c0 = u2f(base4[0] + (uint32_t)d0);
        for (int d1 = -R; d1 <= R; d1++) {
            float c1 = u2f(base4[1] + (uint32_t)d1);
            double p01 = (double)c0 * (double)c1;
            for (int d2 = -R; d2 <= R; d2++) {
                float c2 = u2f(base4[2] + (uint32_t)d2);
                double p012 = p01 * (double)c2;
                for (int d3 = -R; d3 <= R; d3++) {
                    float c3 = u2f(base4[3] + (uint32_t)d3);
                    double prod = p012 * (double)c3;
                    if (fabs(prod - target_prod) > tol) continue;
                    int cnt = 0;
                    for (int k = 0; k < N; k++) {
                        float v = (mode == 0) ? up0[k] : yl0[k];
                        v = (((v * c0) * c1) * c2) * c3;
                        if (mode == 1) v *= 6.0f;
                        if (f2u(v) == h_ora[k]) cnt++;
                    }
                    if (cnt > bc) {
                        bc = cnt;
                        bd[0]=d0; bd[1]=d1; bd[2]=d2; bd[3]=d3;
                    }
                }
            }
        }
    }
    *best_cnt = bc;
    for (int i = 0; i < 4; i++) best_d[i] = bd[i];
}
"""
cf = SCRATCH / "search_4mul.c"; sf = SCRATCH / "libsearch_4mul.dylib"
cf.write_text(C_SRC)
subprocess.run(["clang", "-O3", "-ffp-contract=off", "-fPIC", "-shared", str(cf), "-lm", "-o", str(sf)], check=True)
lib4 = ctypes.CDLL(str(sf))
lib4.search_4mul.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)
]


def f2u(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def u2f(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def main():
    # 1. Collect 64 exact/random mantissas at fc=60, p3=4, bs=1!
    lp4 = design_butt_lp_f32(60.0, 2, 48000.0) * 2
    b0_lp = lp4[0][0]
    rng = np.random.default_rng(101)
    amps = [f32((16 + k) / 16.0) for k in range(16)] + [f32(float(v)) for v in rng.uniform(0.5, 2.0, 48)]
    N = len(amps)
    yl0 = (ctypes.c_float * N)(*[f32(f32(a * b0_lp) * b0_lp) for a in amps])
    up0 = (ctypes.c_float * N)(*[f32(6.0 * yl0[i]) for i in range(N)])
    h_ora_list = []
    for a in amps:
        inter = array.array("f", [0.0] * 32); inter[0] = a; inter[1] = a
        out = oracle.run_box("VirtBass", inter, block_size=1, overrides=[("VirtBass",1,2.0),("VirtBass",2,60.0),("VirtBass",3,4.0)])
        h_ora_list.append(f2u(out[0]))
    h_ora = (ctypes.c_uint32 * N)(*h_ora_list)

    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    b0_udc = [f2u(s[0]) for s in sd]
    g_tgt = 2.061058555e-5

    print("=== 1. Exhaustive +-5 ULP 4-mul search over ALL 24 perms of unity_DC (pre6, post6, fold6) ===")
    top = []
    for perm in itertools.permutations([0, 1, 2, 3]):
        for mode in [0, 1]:  # pre6, post6
            b4 = (ctypes.c_uint32 * 4)(*[b0_udc[i] for i in perm])
            bc = ctypes.c_int(); bd = (ctypes.c_int * 4)()
            lib4.search_4mul(yl0, up0, h_ora, N, b4, 5, mode, g_tgt, ctypes.byref(bc), bd)
            top.append((bc.value, perm, "pre6" if mode == 0 else "post6", list(bd)))
    top.sort(reverse=True)
    for bc, perm, mname, bd in top[:10]:
        print(f"  unity_DC {mname:5s} perm={perm}: best={bc:2d}/{N} d={bd}")

    # Also test fold6 on each section for top 6 perms with s0 last!
    top_f6 = []
    for perm in [(2,3,1,0), (3,2,1,0), (3,1,2,0), (2,1,3,0), (1,2,3,0), (1,3,2,0)]:
        for fpos in range(4):
            b4_l = [f2u(sd[perm[p]][0] * (6.0 if p == fpos else 1.0)) for p in range(4)]
            b4 = (ctypes.c_uint32 * 4)(*b4_l)
            bc = ctypes.c_int(); bd = (ctypes.c_int * 4)()
            lib4.search_4mul(yl0, up0, h_ora, N, b4, 5, 2, 6.0 * g_tgt, ctypes.byref(bc), bd)
            top_f6.append((bc.value, perm, fpos, list(bd)))
    top_f6.sort(reverse=True)
    for bc, perm, fpos, bd in top_f6[:6]:
        print(f"  unity_DC fold6(pos={fpos}) perm={perm}: best={bc:2d}/{N} d={bd}")

    # 2. ALSO TEST: raw_antoniou, inv_den, ind_linf, ind_l2, eq_g on ALL 24 perms!
    g_tot = math.prod(s[0] for s in sd)
    from scipy.signal import freqz
    w = np.linspace(0, math.pi, 4096)
    linf = [float(np.max(np.abs(freqz([1, s[1]/s[0], 0 if i==0 else 1], [1, s[3], s[4]], worN=w)[1]))) for i, s in enumerate(sd)]
    l2   = [float(np.sqrt(np.mean(np.abs(freqz([1, s[1]/s[0], 0 if i==0 else 1], [1, s[3], s[4]], worN=w)[1])**2))) for i, s in enumerate(sd)]
    schemes = [
        ("eq_g",     [f2u(g_tot**0.25)]*4),
        ("ind_linf", [f2u(g_tot*linf[1]*linf[2]*linf[3]), f2u(1/linf[1]), f2u(1/linf[2]), f2u(1/linf[3])]),
        ("ind_l2",   [f2u(g_tot*l2[1]*l2[2]*l2[3]), f2u(1/l2[1]), f2u(1/l2[2]), f2u(1/l2[3])]),
    ]
    print("\n=== 2. Other 4-mul schemes (eq_g, ind_linf, ind_l2) +-5 ULP ===")
    for sname, b0_s in schemes:
        best = (-1, None, None, None)
        for perm in [(2,3,1,0), (3,2,1,0), (3,1,2,0), (2,1,3,0), (0,1,2,3), (1,2,3,0)]:
            for mode in [0, 1]:
                b4 = (ctypes.c_uint32 * 4)(*[b0_s[i] for i in perm])
                bc = ctypes.c_int(); bd = (ctypes.c_int * 4)()
                lib4.search_4mul(yl0, up0, h_ora, N, b4, 5, mode, g_tgt, ctypes.byref(bc), bd)
                if bc.value > best[0]:
                    best = (bc.value, perm, "pre6" if mode == 0 else "post6", list(bd))
        print(f"  {sname:10s}: best={best[0]:2d}/{N} perm={best[1]} mode={best[2]} d={best[3]}")

    # 3. CHECK m2[0] at fc=119.653, p3=8 (PROVEN 0 ULP LR8_LP!) on 16 exact mantissas!
    print("\n=== 3. Check m2[0] at fc=119.653, p3=8 (PROVEN 0 ULP LR8_LP!) ===")
    lp8 = design_butt_lp_f32(119.65323638916016, 4, 48000.0) * 2
    rs8 = []
    for a in amps[:16]:
        inter = array.array("f", [0.0] * 32); inter[0] = a; inter[1] = a
        out = oracle.run_box("VirtBass", inter, block_size=1, overrides=[("VirtBass",1,2.0)])
        v = a
        for s in lp8: v = f32(v * s[0])
        rs8.append(out[0] / (6.0 * v))
    print(f"  p3=8 fc=119.653: mean m0/(6*yl0) = {np.mean(rs8):.12e} ({f32hex(np.mean(rs8))}), std = {np.std(rs8):.3e}")


if __name__ == "__main__":
    main()
