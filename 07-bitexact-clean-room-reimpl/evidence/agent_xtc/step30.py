"""Step 30: Inspect all 95 taps of h_avg (Mix=0%, Tukey=0) and test zvmul(k=1), non-FMA, FMA, and DFT_zrop variants!"""
import array
import ctypes
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")

N = 12288
ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0)]
shifts = [0, 32, 64, 96, 128, 192, 256, 320]
h_avg = [0.0] * 95
refs = {}
for sh in shifts:
    imp = array.array("f", [0.0]) * (N * 2); imp[(10240 + sh) * 2] = 1.0
    o = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov)
    L, _ = oracle.deinterleave(o, 2)
    refs[sh] = array.array("f", L[10240:10240+512])
    for k in range(95):
        h_avg[k] += L[10240 + sh + k] / len(shifts)

# Also compute std across the 8 shifts for each tap k=0..94 to distinguish true h[k] from DFT640 noise!
print("=== Top 15 taps of h_avg (k != 10) with mean and std across 8 shifts ===")
rows = []
for k in range(95):
    if k == 10: continue
    vals = [refs[sh][sh + k] for sh in shifts]
    m = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - m)**2 for v in vals) / len(vals))
    rows.append((abs(m), k, m, sd))
rows.sort(reverse=True)
for _, k, m, sd in rows[:15]:
    print(f"  k={k:2d}: mean={m:+.6e}  std={sd:.3e}  (t-stat={abs(m)/(sd/math.sqrt(8)+1e-30):.1f})")

# Check if we run XTC with gd_pct = 50% (delay = 47) and Mix=0%, Tukey=0 -> do the spikes move to k = 47 - 8 = 39 and 47 - 7 = 40?!
print("\n=== Check if spikes at k=2,3 move with delay=47 (gd_pct=50%) ===")
ov50 = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0), ("XTC", 14, 50.0)]
h50 = [0.0] * 95
for sh in [0, 64, 128, 256]:
    imp = array.array("f", [0.0]) * (N * 2); imp[(10240 + sh) * 2] = 1.0
    o = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov50)
    L, _ = oracle.deinterleave(o, 2)
    for k in range(95): h50[k] += L[10240 + sh + k] / 4.0
top50 = sorted([(abs(h50[k]), k, h50[k]) for k in range(95) if k != 47], reverse=True)[:10]
for _, k, m in top50:
    print(f"  k={k:2d} (k-47={k-47:+3d}): mean={m:+.6e}")

# Now test zvmul(k=1), scalar no-fma, scalar fma, and also check WHAT happens when we compare
# DIFFERENT ways of calling vDSP_DFT_zrop(N=640) on sh=256!
c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *a64(size_t n) {
    void *p = NULL;
    posix_memalign(&p, 64, ((n * sizeof(float) + 63) & ~63ULL));
    memset(p, 0, ((n * sizeof(float) + 63) & ~63ULL));
    return (float *)p;
}

void test_mul_variants(const float *h95, const float *ref512, int sh) {
    const size_t N = 640, N2 = 320;
    int target = sh + 10;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);
    float *tmp = a64(N), *out = a64(N);
    float *xr = a64(N2), *xi = a64(N2), *Xr = a64(N2), *Xi = a64(N2);
    float *hr = a64(N2), *hi = a64(N2), *Hr = a64(N2), *Hi = a64(N2);
    float *Yr = a64(N2), *Yi = a64(N2), *yr = a64(N2), *yi = a64(N2);
    DSPSplitComplex xs={xr,xi}, Xs={Xr,Xi}, hs={hr,hi}, Hs={Hr,Hi}, Ys={Yr,Yi}, ys={yr,yi};

    tmp[128 + sh] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);

    memset(tmp, 0, N*4); memcpy(tmp + 512, h95, 95 * 4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    float inv4N = 1.0f / (float)(4*N);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);

    double ss=0;
    for (int i=0;i<512;i++) if(i!=target) ss += (double)ref512[i]*ref512[i];

    for (int m = 0; m < 6; m++) {
        if (m == 0) {
            vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1);
            Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
        } else if (m == 1) {
            /* Start zvmul at k=1 (unaligned!) */
            DSPSplitComplex X1={Xr+1, Xi+1}, H1={Hr+1, Hi+1}, Y1={Yr+1, Yi+1};
            vDSP_zvmul(&X1, 1, &H1, 1, &Y1, 1, N2 - 1, 1);
            Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
        } else if (m == 2) {
            /* Pure non-FMA scalar */
            Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
            for (size_t k = 1; k < N2; k++) {
                volatile float a = Xr[k]*Hr[k], b = Xi[k]*Hi[k];
                volatile float c = Xr[k]*Hi[k], d = Xi[k]*Hr[k];
                Yr[k] = a - b; Yi[k] = c + d;
            }
        } else if (m == 3) {
            /* FMA: fma(Xr, Hr, -Xi*Hi) */
            Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
            for (size_t k = 1; k < N2; k++) {
                Yr[k] = fmaf(Xr[k], Hr[k], -(Xi[k]*Hi[k]));
                Yi[k] = fmaf(Xr[k], Hi[k],  (Xi[k]*Hr[k]));
            }
        } else if (m == 4) {
            /* FMA reversed: fma(-Xi, Hi, Xr*Hr) */
            Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
            for (size_t k = 1; k < N2; k++) {
                Yr[k] = fmaf(-Xi[k], Hi[k], Xr[k]*Hr[k]);
                Yi[k] = fmaf( Xi[k], Hr[k], Xr[k]*Hi[k]);
            }
        } else if (m == 5) {
            /* Exact f64 complex mul cast to f32 */
            Yr[0] = (float)((double)Xr[0]*(double)Hr[0]);
            Yi[0] = (float)((double)Xi[0]*(double)Hi[0]);
            for (size_t k = 1; k < N2; k++) {
                Yr[k] = (float)((double)Xr[k]*Hr[k] - (double)Xi[k]*Hi[k]);
                Yi[k] = (float)((double)Xr[k]*Hi[k] + (double)Xi[k]*Hr[k]);
            }
        }
        vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
        vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
        double sp=0, dot=0, sd=0; int eq=0;
        for (int i=0;i<512;i++){
            uint32_t ua,ub; memcpy(&ua,&ref512[i],4); memcpy(&ub,&out[i],4); if(ua==ub) eq++;
            if(i!=target){ float d=ref512[i]-out[i]; sp+=out[i]*out[i]; dot+=ref512[i]*out[i]; sd+=d*d; }
        }
        const char *names[] = {"zvmul(0..319)", "zvmul(1..319)", "scalar_nofma", "fma_1", "fma_2", "f64_mul"};
        printf("  sh=%3d %-15s: eq=%3d/512 rms_d=%.3e corr=%+.6f\n", sh, names[m], eq, sqrt(sd/511), dot/sqrt(ss*sp));
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
    free(tmp); free(out); free(xr); free(xi); free(Xr); free(Xi);
    free(hr); free(hi); free(Hr); free(Hi); free(Yr); free(Yi); free(yr); free(yi);
}
"""
(SCRATCH / "step30.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step30.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep30.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep30.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_mul_variants.argtypes = [_fp, _fp, ctypes.c_int]
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)
h_avg_f = array.array("f", h_avg)
print("\n=== Testing complex mul variants on sh=0 and sh=256 ===")
for sh in [0, 256]:
    lib.test_mul_variants(ptr(h_avg_f), ptr(refs[sh]), sh)
