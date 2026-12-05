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
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")

C_SRC = r"""
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// Exhaustive search over all 2^23 mantissas M1 in [1.0, 2.0) for:
//   v[k] = (yl0[k] * M1) * M2  matching h_ora[k] on k=0..N-1!
void search_2mul(const float *yl0, const uint32_t *h_ora, int N, double g6,
                 uint32_t *best_m1, uint32_t *best_m2, int *best_cnt) {
    int max_c = -1;
    uint32_t bm1 = 0, bm2 = 0;
    uint32_t start = 0x3f800000u; // 1.0f
    for (uint32_t m = 0; m < (1u << 23); m++) {
        float c1 = u2f(start | m);
        float c2_0 = (float)(g6 / (double)c1);
        uint32_t u2 = f2u(c2_0);
        // Check u2-1, u2, u2+1 on first 8 samples as fast filter!
        for (int d = -1; d <= 1; d++) {
            float c2 = u2f(u2 + (uint32_t)d);
            // Fast check k=0, 1, 7, 8
            if (f2u((yl0[0] * c1) * c2) != h_ora[0]) continue;
            if (f2u((yl0[1] * c1) * c2) != h_ora[1]) continue;
            if (f2u((yl0[7] * c1) * c2) != h_ora[7]) continue;
            if (f2u((yl0[8] * c1) * c2) != h_ora[8]) continue;
            int cnt = 0;
            for (int k = 0; k < N; k++) {
                if (f2u((yl0[k] * c1) * c2) == h_ora[k]) cnt++;
            }
            if (cnt > max_c) {
                max_c = cnt;
                bm1 = start | m;
                bm2 = u2 + (uint32_t)d;
            }
        }
    }
    *best_m1 = bm1;
    *best_m2 = bm2;
    *best_cnt = max_c;
}
"""

cf = SCRATCH / "search_2mul.c"
sf = SCRATCH / "libsearch_2mul.dylib"
cf.write_text(C_SRC)
subprocess.run(["clang", "-O3", "-ffp-contract=off", "-fPIC", "-shared", str(cf), "-o", str(sf)], check=True)
lib = ctypes.CDLL(str(sf))
lib.search_2mul.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32), ctypes.c_int, ctypes.c_double,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int)
]


def f32_to_hex(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def hex_to_f32(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def main():
    g6 = 6.0 * 2.0610585558e-5
    for fc in [60.0, 230.0]:
        lp4 = design_butt_lp_f32(fc, 2, 48000.0) * 2
        b0_lp = lp4[0][0]
        base_a = f32_to_hex(1.0)
        amps = [hex_to_f32(base_a + k) for k in range(129)]
        m0_ora = []
        for a in amps:
            inter = array.array("f", [0.0] * 32)
            inter[0] = a; inter[1] = a
            out = oracle.run_box("VirtBass", inter, block_size=1, overrides=[
                ("VirtBass", 1, 2.0), ("VirtBass", 2, fc), ("VirtBass", 3, 4.0)
            ])
            m0_ora.append(out[0])
        h_ora = (ctypes.c_uint32 * 129)(*[f32_to_hex(v) for v in m0_ora])
        yl0 = (ctypes.c_float * 129)(*[f32(f32(a * b0_lp) * b0_lp) for a in amps])

        # Also check dm_ora FFT at fc=230!
        ho = np.array([f32_to_hex(v) for v in m0_ora], dtype=np.int64)
        dm = np.diff(ho)
        F = np.abs(np.fft.rfft(dm.astype(np.float64) - np.mean(dm)))
        freqs = np.fft.rfftfreq(128, 1.0)
        top = np.argsort(F)[-3:][::-1]
        print(f"\n=== fc={fc} Hz ===")
        print("  dm counts:", {int(v): int(np.sum(dm == v)) for v in sorted(set(dm))})
        print("  top3 FFT:", [(round(float(freqs[i]), 5), round(float(F[i]), 2)) for i in top])

        bm1, bm2, bcnt = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_int()
        lib.search_2mul(yl0, h_ora, 129, g6, ctypes.byref(bm1), ctypes.byref(bm2), ctypes.byref(bcnt))
        print(f"  EXHAUSTIVE 2^23 2-mul search: best={bcnt.value}/129 at M1=0x{bm1.value:08x} ({hex_to_f32(bm1.value):.8f}), M2=0x{bm2.value:08x} ({hex_to_f32(bm2.value):.10e})")


if __name__ == "__main__":
    main()
