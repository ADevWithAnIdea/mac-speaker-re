import ctypes
import math
import struct
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")

C_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

typedef struct {
    const float *x;         // input vector (N_full)
    const double *xd;       // double(x)
    const double *e_tgt;    // zero-mean unit-norm target error (N_fast, and N_full)
    const double *e_full;   // zero-mean unit-norm target error (N_full)
    int N_fast;
    int N_full;
    uint32_t m_start;
    uint32_t m_end;
    double best_corr;
    uint32_t best_m;
    double top_corr[8];
    uint32_t top_m[8];
} Job;

static void *worker(void *arg) {
    Job *j = (Job *)arg;
    const float *x = j->x;
    const double *xd = j->xd;
    const double *ef = j->e_tgt;
    const double *eall = j->e_full;
    const int Nf = j->N_fast;
    const int Nall = j->N_full;

    for (int t = 0; t < 8; t++) { j->top_corr[t] = -2.0; j->top_m[t] = 0; }

    const uint32_t base = 0x3f800000u;
    for (uint32_t m = j->m_start; m < j->m_end; m++) {
        float c = u2f(base | m);
        double cd = (double)c;
        double inv_cd = 1.0 / cd;
        // Fast dot on Nf samples: e1[i] = ((float)(x[i] * c) / (xd[i] * cd) - 1.0)
        // Since ef is zero-mean and sum(ef^2)=1, corr ~ dot(e1, ef) / sqrt(sum(e1^2))
        double dot = 0.0, s2 = 0.0;
        for (int i = 0; i < Nf; i++) {
            float z = x[i] * c;
            double e = ((double)z * inv_cd * xd[i]) - 1.0;
            dot += e * ef[i];
            s2 += e * e;
        }
        double corr_f = (s2 > 0.0) ? (dot / sqrt(s2)) : 0.0;
        if (corr_f > 0.22 || corr_f < -0.22) {
            // Re-evaluate on ALL Nall samples!
            double d2 = 0.0, ss = 0.0, sm = 0.0;
            for (int i = 0; i < Nall; i++) {
                float z = x[i] * c;
                double e = ((double)z * inv_cd * xd[i]) - 1.0;
                sm += e;
                d2 += e * eall[i];
                ss += e * e;
            }
            double var = ss - (sm * sm) / (double)Nall;
            double corr_all = (var > 0.0) ? (d2 / sqrt(var)) : 0.0;
            // Insert into top 8 by |corr_all| (actually positive corr_all!)
            if (corr_all > j->top_corr[7]) {
                int pos = 7;
                while (pos > 0 && corr_all > j->top_corr[pos - 1]) {
                    j->top_corr[pos] = j->top_corr[pos - 1];
                    j->top_m[pos] = j->top_m[pos - 1];
                    pos--;
                }
                j->top_corr[pos] = corr_all;
                j->top_m[pos] = base | m;
            }
        }
    }
    j->best_corr = j->top_corr[0];
    j->best_m = j->top_m[0];
    return NULL;
}

void scan_all_mantissas(
    const float *x, const double *e_tgt_fast, const double *e_tgt_full,
    int N_fast, int N_full, int n_threads,
    uint32_t *out_m, double *out_corr
) {
    double *xd = (double *)malloc((size_t)N_full * sizeof(double));
    for (int i = 0; i < N_full; i++) xd[i] = 1.0 / (double)x[i];

    pthread_t th[32];
    Job jobs[32];
    if (n_threads > 32) n_threads = 32;
    uint32_t total = (1u << 23);
    for (int t = 0; t < n_threads; t++) {
        jobs[t].x = x;
        jobs[t].xd = xd;
        jobs[t].e_tgt = e_tgt_fast;
        jobs[t].e_full = e_tgt_full;
        jobs[t].N_fast = N_fast;
        jobs[t].N_full = N_full;
        jobs[t].m_start = (uint32_t)(((uint64_t)total * (uint64_t)t) / (uint64_t)n_threads);
        jobs[t].m_end   = (uint32_t)(((uint64_t)total * (uint64_t)(t + 1)) / (uint64_t)n_threads);
        pthread_create(&th[t], NULL, worker, &jobs[t]);
    }
    for (int t = 0; t < n_threads; t++) pthread_join(th[t], NULL);

    // Collect top 8 overall
    double bc[8]; uint32_t bm[8];
    for (int k = 0; k < 8; k++) { bc[k] = -2.0; bm[k] = 0; }
    for (int t = 0; t < n_threads; t++) {
        for (int k = 0; k < 8; k++) {
            double c = jobs[t].top_corr[k];
            uint32_t m = jobs[t].top_m[k];
            if (c > bc[7]) {
                int pos = 7;
                while (pos > 0 && c > bc[pos - 1]) {
                    bc[pos] = bc[pos - 1]; bm[pos] = bm[pos - 1]; pos--;
                }
                bc[pos] = c; bm[pos] = m;
            }
        }
    }
    for (int k = 0; k < 8; k++) { out_m[k] = bm[k]; out_corr[k] = bc[k]; }
    free(xd);
}
"""

cf = SCRATCH / "peel_scan.c"
sf = SCRATCH / "libpeel_scan.dylib"
cf.write_text(C_SRC)
subprocess.run(["clang", "-O3", "-ffp-contract=off", "-fPIC", "-shared", str(cf), "-lpthread", "-lm", "-o", str(sf)], check=True)
lib = ctypes.CDLL(str(sf))
lib.scan_all_mantissas.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double)
]


def f2u(x): return struct.unpack("<I", struct.pack("<f", float(x)))[0]
def u2f(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def run_scan(x_f32, err_vec, n_fast=256, n_threads=12):
    N = len(x_f32)
    # Zero-mean, unit-norm for fast and full!
    ef = err_vec[:n_fast].astype(np.float64).copy()
    ef -= np.mean(ef); ef /= np.linalg.norm(ef)
    eall = err_vec.astype(np.float64).copy()
    eall -= np.mean(eall); eall /= np.linalg.norm(eall)

    xc = np.ascontiguousarray(x_f32, dtype=np.float32)
    om = (ctypes.c_uint32 * 8)()
    oc = (ctypes.c_double * 8)()
    t0 = time.time()
    lib.scan_all_mantissas(
        xc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ef.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        eall.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_fast, N, n_threads, om, oc
    )
    dt = time.time() - t0
    return [(om[k], oc[k]) for k in range(8)], dt


def main():
    d60 = np.load(SCRATCH / "polish113_data.npz")
    d230 = np.load(SCRATCH / "polish114_data230.npz")
    yl0 = np.concatenate([d60["yl0"], d230["yl0"]])
    o0  = np.concatenate([d60["o0"],  d230["o0"]])
    # Shuffle order so first 256 samples span ALL bins [1.0, 2.0) uniformly!
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(yl0))
    yl0 = yl0[perm]; o0 = o0[perm]

    # 0. Sanity control on synthetic 4-mul chain!
    print("=== 0. CONTROL: Synthetic 4-mul chain peel-off test ===")
    c_true = [np.float32(1.2345678), np.float32(1.6543210), np.float32(1.0789123), np.float32(1.4444444)]
    z = yl0.copy()
    for c in c_true: z = np.float32(z * c)
    prod_t = float(np.mean(z.astype(np.float64) / yl0.astype(np.float64)))
    err_t = z.astype(np.float64) / (prod_t * yl0.astype(np.float64)) - 1.0
    top, dt = run_scan(yl0, err_t, n_fast=256, n_threads=12)
    print(f"  True c1 = 0x{f2u(c_true[0]):08x} ({float(c_true[0]):.7f}) | Scan took {dt:.2f}s | Top 3: " +
          ", ".join(f"0x{m:08x}({u2f(m):.7f}):{c:+.4f}" for m, c in top[:3]))

    # 1. NOW PEEL OFF ORACLE c1, c2, c3, c4 ONE BY ONE!!
    print("\n=== 1. ORACLE PEEL-OFF: Scanning ALL 2^23 mantissas for c1, c2, c3, c4! ===")
    g6_ora = float(np.mean(o0.astype(np.float64) / yl0.astype(np.float64)))
    cur_x = yl0.copy()
    cur_err = o0.astype(np.float64) / (g6_ora * yl0.astype(np.float64)) - 1.0
    found = []
    for step in range(5):
        top, dt = run_scan(cur_x, cur_err, n_fast=256, n_threads=12)
        print(f"\n  Step {step+1} (scan {dt:.2f}s):")
        for k in range(5):
            m, cc = top[k]
            print(f"    #{k+1}: 0x{m:08x} (mant={u2f(m):.8f})  corr = {cc:+.5f}")
        best_m, best_c = top[0]
        if best_c < 0.12:
            print("  No significant correlation left — stopping peel!")
            break
        c_f = np.float32(u2f(best_m))
        found.append(best_m)
        # Update cur_x = f32(cur_x * c_f), and subtract its exact relative rounding error!
        nxt_x = np.float32(cur_x * c_f)
        # Note: exact relative error remaining from nxt_x to o0!
        g_rem = float(np.mean(o0.astype(np.float64) / nxt_x.astype(np.float64)))
        cur_err = o0.astype(np.float64) / (g_rem * nxt_x.astype(np.float64)) - 1.0
        cur_x = nxt_x
        # Check if 1 final multiply now matches o0 to 100%!
        o0_u = np.frombuffer(o0.tobytes(), dtype=np.uint32)
        c_last = np.float32(g_rem)
        v_test = np.float32(cur_x * c_last)
        vu = np.frombuffer(v_test.tobytes(), dtype=np.uint32)
        hits = int(np.sum(vu == o0_u))
        print(f"  After peeling {len(found)} muls -> remaining 1-mul c_last=0x{f2u(c_last):08x} ({float(c_last):.8e}): EXACT HITS = {hits}/{len(o0)} ({100*hits/len(o0):.2f}%)!")
        if hits == len(o0):
            print("  >>> 100.00% EXACT BIT-MATCH ON ALL 4,608 SAMPLES!! <<<")
            break


if __name__ == "__main__":
    main()
