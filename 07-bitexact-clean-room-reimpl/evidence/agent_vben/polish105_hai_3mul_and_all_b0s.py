import array
import ctypes
import itertools
import math
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.signal import freqz

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex

C_SRC = r"""
#include <stdint.h>
#include <string.h>
#include <math.h>
static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// Exhaustive search over all 2^23 mantissas c1 in [1, 2) for:
// mode=0: (yl0 * c1) * c2             (c1*c2 = 6*g)
// mode=1: ((6*yl0) * c1) * c2         (c1*c2 = g)
// mode=2: ((yl0 * c1) * c2) * 6       (c1*c2 = g)
// mode=3: ((yl0 * c1) * 6) * c2       (c1*c2 = g)
void search_3mul(const float *yl0, const float *up0, const uint32_t *h_ora, int N,
                 double prod_tgt, int mode,
                 uint32_t *best_c1, uint32_t *best_c2, int *best_cnt) {
    int bc = -1;
    uint32_t b1 = 0, b2 = 0;
    uint32_t start = 0x3f800000u;
    for (uint32_t m = 0; m < (1u << 23); m++) {
        float c1 = u2f(start | m);
        float c2_0 = (float)(prod_tgt / (double)c1);
        uint32_t u2 = f2u(c2_0);
        for (int d = -2; d <= 2; d++) {
            float c2 = u2f(u2 + (uint32_t)d);
            // Fast 3-sample filter on k=0, 1, 2 (require at least 2/3 match to enter full loop, or 3/3!)
            int hit = 0;
            for (int k = 0; k < 4; k++) {
                float v;
                if (mode == 0)      v = (yl0[k] * c1) * c2;
                else if (mode == 1) v = (up0[k] * c1) * c2;
                else if (mode == 2) v = ((yl0[k] * c1) * c2) * 6.0f;
                else                v = ((yl0[k] * c1) * 6.0f) * c2;
                if (f2u(v) == h_ora[k]) hit++;
            }
            if (hit < 4) continue;
            int cnt = 4;
            for (int k = 4; k < N; k++) {
                float v;
                if (mode == 0)      v = (yl0[k] * c1) * c2;
                else if (mode == 1) v = (up0[k] * c1) * c2;
                else if (mode == 2) v = ((yl0[k] * c1) * c2) * 6.0f;
                else                v = ((yl0[k] * c1) * 6.0f) * c2;
                if (f2u(v) == h_ora[k]) cnt++;
            }
            if (cnt > bc) {
                bc = cnt; b1 = start | m; b2 = u2 + (uint32_t)d;
            }
        }
    }
    *best_c1 = b1; *best_c2 = b2; *best_cnt = bc;
}
"""
cf = SCRATCH / "search_3mul.c"; sf = SCRATCH / "libsearch_3mul.dylib"
cf.write_text(C_SRC)
subprocess.run(["clang", "-O3", "-ffp-contract=off", "-fPIC", "-shared", str(cf), "-lm", "-o", str(sf)], check=True)
lib3 = ctypes.CDLL(str(sf))
lib3.search_3mul.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
    ctypes.c_double, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int)
]
lib4 = ctypes.CDLL(str(SCRATCH / "libsearch_4mul.dylib"))
lib4.search_4mul.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)
]


def f2u(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def u2f(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def main():
    # Use 64 exact/random mantissas at fc=60, p3=4, bs=1!
    lp4 = design_butt_lp_f32(60.0, 2, 48000.0) * 2
    b0_lp = lp4[0][0]
    rng = np.random.default_rng(101)
    amps = [f32((16 + k) / 16.0) for k in range(16)] + [f32(float(v)) for v in rng.uniform(0.5, 2.0, 48)]
    N = len(amps)
    yl0 = (ctypes.c_float * N)(*[f32(f32(a * b0_lp) * b0_lp) for a in amps])
    up0 = (ctypes.c_float * N)(*[f32(6.0 * yl0[i]) for i in range(N)])
    h_ora_60 = []
    for a in amps:
        inter = array.array("f", [0.0] * 32); inter[0] = a; inter[1] = a
        out = oracle.run_box("VirtBass", inter, block_size=1, overrides=[("VirtBass",1,2.0),("VirtBass",2,60.0),("VirtBass",3,4.0)])
        h_ora_60.append(f2u(out[0]))
    h_ora = (ctypes.c_uint32 * N)(*h_ora_60)

    g_tgt = 2.061058555e-5
    print("=== 1. EXHAUSTIVE 2^23 search over ALL 2-mul and 3-mul chains (fc=60, 64 mantissas) ===")
    for mode, nm, ptgt in [
        (0, "2-mul: yl0 * c1 * c2",         6.0 * g_tgt),
        (1, "3-mul pre6: (6*yl0)*c1*c2",    g_tgt),
        (2, "3-mul post6: (yl0*c1*c2)*6",   g_tgt),
        (3, "3-mul mid6: ((yl0*c1)*6)*c2",  g_tgt),
    ]:
        b1, b2, bc = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_int()
        lib3.search_3mul(yl0, up0, h_ora, N, ptgt, mode, ctypes.byref(b1), ctypes.byref(b2), ctypes.byref(bc))
        print(f"  {nm:30s}: best={bc.value:2d}/{N} c1=0x{b1.value:08x} ({u2f(b1.value):.7f}) c2=0x{b2.value:08x} ({u2f(b2.value):.9e})")

    # 2. Test remaining 4-mul schemes: cum_inf, cum_l2, den_dc (1+a1+a2), inv_num (1/(2+b1)), 1-a2!
    print("\n=== 2. Test cum_inf, cum_l2, den_dc, inv_num, 1-a2 in search_4mul (+-5 ULP) ===")
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    w = np.linspace(0, math.pi, 4096)

    extra_schemes = []
    for perm in [(2,3,1,0), (3,2,1,0), (0,1,2,3), (1,2,3,0)]:
        for nm in ["inf", "l2"]:
            b0s = [0.0]*4; Hc = np.ones_like(w, dtype=np.complex128); pg = 1.0
            for pos, i in enumerate(perm):
                s = sd[i]
                Hc = Hc * freqz([1, s[1]/s[0], 0 if i==0 else 1], [1, s[3], s[4]], worN=w)[1]
                if pos < 3:
                    sc = float(np.max(np.abs(Hc))) if nm=="inf" else float(np.sqrt(np.mean(np.abs(Hc)**2)))
                    gi = 1/sc; Hc *= gi; b0s[i] = gi; pg *= gi
                else:
                    b0s[i] = g_tot / pg
            extra_schemes.append((f"cum_{nm} {perm}", [f2u(v) for v in b0s], [perm]))

    # den_dc: b0_i = 1+a1+a2 on s1..s3, rem on s0
    d_dc = [1.0 + sd[i][3] + sd[i][4] for i in range(4)]
    extra_schemes.append(("den_dc", [f2u(g_tot/(d_dc[1]*d_dc[2]*d_dc[3])), f2u(d_dc[1]), f2u(d_dc[2]), f2u(d_dc[3])], [(2,3,1,0), (3,2,1,0)]))
    # inv_num: b0_i = 1/(2+b1n) on s1..s3, rem on s0
    inv_n = [1.0 / (2.0 + sd[i][1]/sd[i][0]) for i in range(4)]
    extra_schemes.append(("inv_num", [f2u(g_tot/(inv_n[1]*inv_n[2]*inv_n[3])), f2u(inv_n[1]), f2u(inv_n[2]), f2u(inv_n[3])], [(2,3,1,0), (3,2,1,0)]))
    # (1-a2)/2 on s1..s3
    oma2 = [0.5*(1.0 - sd[i][4]) for i in range(4)]
    extra_schemes.append(("half_1-a2", [f2u(g_tot/(oma2[1]*oma2[2]*oma2[3])), f2u(oma2[1]), f2u(oma2[2]), f2u(oma2[3])], [(2,3,1,0), (3,2,1,0)]))

    for sname, b0_s, perms in extra_schemes:
        best = (-1, None, None, None)
        for perm in perms:
            for mode in [0, 1]:
                b4 = (ctypes.c_uint32 * 4)(*[b0_s[i] for i in perm])
                bc = ctypes.c_int(); bd = (ctypes.c_int * 4)()
                lib4.search_4mul(yl0, up0, h_ora, N, b4, 5, mode, g_tgt, ctypes.byref(bc), bd)
                if bc.value > best[0]:
                    best = (bc.value, perm, "pre6" if mode == 0 else "post6", list(bd))
        print(f"  {sname:22s}: best={best[0]:2d}/{N} perm={best[1]} mode={best[2]} d={best[3]}")


if __name__ == "__main__":
    main()
