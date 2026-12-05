"""Step 33: Split Mix=0% residual into inside-95 vs outside-95, and exhaustively sweep vDSP_DFT_zrop/zop(640) calling details!"""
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
def get_clean_mix0(sh, tuk=0.0):
    ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, tuk)]
    for attempt in range(5):
        imp = array.array("f", [0.0]) * (N * 2); imp[(10240 + sh) * 2] = 1.0
        o = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov)
        L, R = oracle.deinterleave(o, 2)
        if max(abs(v) for v in R[10240:10240+512]) == 0.0:
            return array.array("f", L[10240:10240+512])
    raise RuntimeError(f"Failed to get clean Mix=0% at sh={sh}")

ref0_t0   = get_clean_mix0(0, 0.0)
ref256_t0 = get_clean_mix0(256, 0.0)
ref0_tk   = get_clean_mix0(0, 0.19882813096046448)
ref256_tk = get_clean_mix0(256, 0.19882813096046448)

# Check difference between Tukey=0 and Tukey=0.1988 on sh=0 (lags 0..94 vs 95..511)!
print("=== 1. Compare Mix=0% Tukey=0.0 vs Tukey=0.1988 (sh=0) ===")
d_in = [ref0_t0[k] - ref0_tk[k] for k in range(95)]
d_out = [ref0_t0[k] - ref0_tk[k] for k in range(95, 512)]
print(f"  lags 0..94:   max|diff|={max(abs(x) for x in d_in):.3e}, rms={math.sqrt(sum(x*x for x in d_in)/95):.3e}")
print(f"  lags 95..511: max|diff|={max(abs(x) for x in d_out):.3e}, rms={math.sqrt(sum(x*x for x in d_out)/len(d_out)):.3e}")
print("  d_in[0..15]:", [f"{x:+.2e}" for x in d_in[:16]])
print("  d_in[85..94]:", [f"{x:+.2e}" for x in d_in[85:95]])

# Average 8 CLEAN shifts of Mix=0% Tukey=0 AND Tukey=0.1988!
h_t0 = [0.0]*95
h_tk = [0.0]*95
shifts = [0, 32, 64, 96, 128, 192, 256, 320]
for sh in shifts:
    r0 = get_clean_mix0(sh, 0.0)
    rk = get_clean_mix0(sh, 0.19882813096046448)
    for k in range(95):
        h_t0[k] += r0[sh + k] / len(shifts)
        h_tk[k] += rk[sh + k] / len(shifts)
print("\nClean 8-shift avg h_direct (Tukey=0.0) vs (Tukey=0.1988):")
print(f"  Tuk=0.0:    rms(k!=10)={math.sqrt(sum(h_t0[k]**2 for k in range(95) if k!=10)/94):.3e}, max={max(abs(h_t0[k]) for k in range(95) if k!=10):.3e}")
print(f"  Tuk=0.1988: rms(k!=10)={math.sqrt(sum(h_tk[k]**2 for k in range(95) if k!=10)/94):.3e}, max={max(abs(h_tk[k]) for k in range(95) if k!=10):.3e}")
for k in range(15):
    print(f"  k={k:2d}: h_t0={h_t0[k]:+.4e}  h_tk={h_tk[k]:+.4e}  diff={h_t0[k]-h_tk[k]:+.4e}")

# Exhaustive C sweep of vDSP_DFT_zrop(640) & vDSP_DFT_zop(640) knobs on ref0_tk, ref256_tk, ref0_t0, ref256_t0!
c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *a64_off(size_t n, int off_floats) {
    void *p = NULL;
    posix_memalign(&p, 4096, (n + 128) * sizeof(float));
    memset(p, 0, (n + 128) * sizeof(float));
    return ((float *)p) + off_floats;
}

static void eval_split(const char *tag, const float *ref, const float *pred, int sh, int verbose) {
    int target = sh + 10;
    int eq_all = 0, eq_out = 0, n_out = 0;
    double ss_in=0, sp_in=0, dot_in=0, sd_in=0;
    double ss_out=0, sp_out=0, dot_out=0, sd_out=0;
    float mx_out = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &pred[i], 4);
        int is_in = (i >= sh && i < sh + 95);
        if (ua == ub) { eq_all++; if (!is_in) eq_out++; }
        if (i == target) continue;
        float d = fabsf(ref[i] - pred[i]);
        if (is_in) {
            ss_in += (double)ref[i]*ref[i]; sp_in += (double)pred[i]*pred[i];
            dot_in += (double)ref[i]*pred[i]; sd_in += (double)d*d;
        } else {
            n_out++;
            if (d > mx_out) mx_out = d;
            ss_out += (double)ref[i]*ref[i]; sp_out += (double)pred[i]*pred[i];
            dot_out += (double)ref[i]*pred[i]; sd_out += (double)d*d;
        }
    }
    double c_in  = (ss_in > 0 && sp_in > 0) ? dot_in / sqrt(ss_in * sp_in) : 0.0;
    double c_out = (ss_out > 0 && sp_out > 0) ? dot_out / sqrt(ss_out * sp_out) : 0.0;
    if (verbose || eq_all >= 10 || c_out > 0.72) {
        printf("  %-52s eq=%3d/512 (out=%3d/%d) c_in=%+.4f c_out=%+.5f rms_out=%.2e mx_out=%.2e\n",
               tag, eq_all, eq_out, n_out, c_in, c_out, sqrt(sd_out / n_out), mx_out);
    }
}

void sweep_convolver_knobs(const float *ref0, const float *ref256, const float *h95) {
    const size_t N = 640, N2 = 320;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv_sh = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup inv_ind = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_INVERSE);

    /* First check our current baseline with split in/out stats! */
    printf("\n=== 2. Split inside-95 vs outside-95 stats for current baseline ===\n");
    for (int sh_i = 0; sh_i < 2; sh_i++) {
        int sh = sh_i ? 256 : 0;
        const float *ref = sh_i ? ref256 : ref0;

        for (int use_havg = 0; use_havg < 2; use_havg++) {
            float *tmp = a64_off(N, 0), *out = a64_off(N, 0);
            float *xr = a64_off(N2, 0), *xi = a64_off(N2, 0), *Xr = a64_off(N2, 0), *Xi = a64_off(N2, 0);
            float *hr = a64_off(N2, 0), *hi = a64_off(N2, 0), *Hr = a64_off(N2, 0), *Hi = a64_off(N2, 0);
            float *Yr = a64_off(N2, 0), *Yi = a64_off(N2, 0), *yr = a64_off(N2, 0), *yi = a64_off(N2, 0);
            DSPSplitComplex xs={xr,xi}, Xs={Xr,Xi}, hs={hr,hi}, Hs={Hr,Hi}, Ys={Yr,Yi}, ys={yr,yi};

            tmp[128 + sh] = 1.0f;
            vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
            vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);

            memset(tmp, 0, N*4);
            if (use_havg) memcpy(tmp + 512, h95, 95 * 4);
            else tmp[522] = 1.0f;
            vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
            vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
            float inv4N = 1.0f / (float)(4*N);
            vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);

            vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
            vDSP_DFT_Execute(inv_sh, Yr, Yi, yr, yi);
            vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
            char tag[64];
            snprintf(tag, sizeof(tag), "baseline sh=%3d %s", sh, use_havg ? "h_avg" : "delta[10]");
            eval_split(tag, ref, out, sh, 1);
        }
    }

    /* Now sweep ALL combinations of:
     *   geom: 0=(xoff=128, hoff=512, roff=0), 1=(xoff=128, hoff=0, roff=128), 2=(xoff=0, hoff=0, roff=0),
     *         3=(xoff=128, h_rev at 128-k conj=-1, roff=0), 4=(xoff=0, h_rev at (640-k)%640 conj=-1, roff=0)
     *   scale_mode:
     *     0: H *= 1/(4N)
     *     1: h_pre *= 1/(4N)
     *     2: Y *= 1/(4N) before INV
     *     3: out *= 1/(4N) after INV
     *     4: X *= 0.5, H *= 0.5, out *= 1/N
     *     5: X *= 0.5, H *= 1/(2N)
     *     6: x_pre *= 1/(2N), H *= 0.5
     *     7: H *= 1/N, out *= 0.25
     *     8: H *= 1/(2N), out *= 0.5
     *     9: X *= 1/(4N) after FWD(X)
     *    10: Y *= 0.25 before INV, out *= 1/N after INV
     *    11: Y *= 1/N before INV, out *= 0.25 after INV
     *   align: 0=(all 64B), 1=(all 16B), 2=(in=64B out=16B), 3=(in=16B out=64B), 4=(unaligned +1)
     *   inplace: 0=OOP, 1=IP
     */
    printf("\n=== 3. Exhaustive sweep on sh=256 (reporting eq>=10 or c_out>0.72) ===\n");
    int sh = 256;
    const float *ref = ref256;
    const float inv4N = 1.0f / (float)(4*N);
    const float inv2N = 1.0f / (float)(2*N);
    const float invN  = 1.0f / (float)N;
    const float half  = 0.5f, qtr = 0.25f;

    int align_in[5]  = {0, 4, 0, 4, 1};
    int align_out[5] = {0, 4, 4, 0, 1};

    double best_cout = -1.0;
    int best_eq = 0;
    char best_tag[128] = "";

    for (int geom = 0; geom < 5; geom++) {
        for (int al = 0; al < 5; al++) {
            for (int ip = 0; ip < 2; ip++) {
                if (ip && al >= 2 && al <= 3) continue; /* in-place has same in/out align */
                for (int sc = 0; sc < 12; sc++) {
                    float *tmp = a64_off(N, 0), *out = a64_off(N, 0);
                    float *xr = a64_off(N2, align_in[al]), *xi = a64_off(N2, align_in[al]);
                    float *Xr = ip ? xr : a64_off(N2, align_out[al]);
                    float *Xi = ip ? xi : a64_off(N2, align_out[al]);
                    float *hr = a64_off(N2, align_in[al]), *hi = a64_off(N2, align_in[al]);
                    float *Hr = ip ? hr : a64_off(N2, align_out[al]);
                    float *Hi = ip ? hi : a64_off(N2, align_out[al]);
                    float *Yr = a64_off(N2, align_out[al]), *Yi = a64_off(N2, align_out[al]);
                    float *yr = ip ? Yr : a64_off(N2, align_in[al]);
                    float *yi = ip ? Yi : a64_off(N2, align_in[al]);
                    DSPSplitComplex xs={xr,xi}, Xs={Xr,Xi}, hs={hr,hi}, Hs={Hr,Hi}, Ys={Yr,Yi}, ys={yr,yi};

                    size_t xoff = (geom == 2 || geom == 4) ? 0 : 128;
                    size_t roff = (geom == 1) ? 128 : 0;

                    /* Prepare x */
                    memset(tmp, 0, N*4);
                    tmp[(xoff + sh) % N] = (sc == 6) ? inv2N : 1.0f;
                    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
                    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
                    if (sc == 4 || sc == 5) { vDSP_vsmul(Xr, 1, &half, Xr, 1, N2); vDSP_vsmul(Xi, 1, &half, Xi, 1, N2); }
                    if (sc == 9) { vDSP_vsmul(Xr, 1, &inv4N, Xr, 1, N2); vDSP_vsmul(Xi, 1, &inv4N, Xi, 1, N2); }

                    /* Prepare h (using delta[10] since we evaluate outside-95!) */
                    memset(tmp, 0, N*4);
                    float hval = (sc == 1) ? inv4N : 1.0f;
                    if (geom == 0) tmp[522] = hval;
                    else if (geom == 1 || geom == 2) tmp[10] = hval;
                    else if (geom == 3) tmp[118] = hval;
                    else tmp[630] = hval;
                    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
                    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
                    if (sc == 0) { vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2); }
                    else if (sc == 4 || sc == 6) { vDSP_vsmul(Hr, 1, &half, Hr, 1, N2); vDSP_vsmul(Hi, 1, &half, Hi, 1, N2); }
                    else if (sc == 5 || sc == 8) { vDSP_vsmul(Hr, 1, &inv2N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv2N, Hi, 1, N2); }
                    else if (sc == 7) { vDSP_vsmul(Hr, 1, &invN, Hr, 1, N2); vDSP_vsmul(Hi, 1, &invN, Hi, 1, N2); }

                    /* Complex mul */
                    if (geom == 3 || geom == 4) {
                        vDSP_zvmul(&Hs, 1, &Xs, 1, &Ys, 1, N2, -1);
                    } else {
                        vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1);
                    }
                    Yr[0] = Xr[0] * Hr[0];
                    Yi[0] = Xi[0] * Hi[0];

                    if (sc == 2) { vDSP_vsmul(Yr, 1, &inv4N, Yr, 1, N2); vDSP_vsmul(Yi, 1, &inv4N, Yi, 1, N2); }
                    else if (sc == 10) { vDSP_vsmul(Yr, 1, &qtr, Yr, 1, N2); vDSP_vsmul(Yi, 1, &qtr, Yi, 1, N2); }
                    else if (sc == 11) { vDSP_vsmul(Yr, 1, &invN, Yr, 1, N2); vDSP_vsmul(Yi, 1, &invN, Yi, 1, N2); }

                    vDSP_DFT_Execute(inv_sh, Yr, Yi, yr, yi);
                    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);

                    float *res = out + roff;
                    if (sc == 3) vDSP_vsmul(res, 1, &inv4N, res, 1, 512);
                    else if (sc == 4 || sc == 10) vDSP_vsmul(res, 1, &invN, res, 1, 512);
                    else if (sc == 7 || sc == 11) vDSP_vsmul(res, 1, &qtr, res, 1, 512);
                    else if (sc == 8) vDSP_vsmul(res, 1, &half, res, 1, 512);

                    /* Score outside-95 */
                    int eq_all=0; double ss=0, sp=0, dot=0;
                    for (int i=0; i<512; i++) {
                        uint32_t ua, ub; memcpy(&ua,&ref[i],4); memcpy(&ub,&res[i],4);
                        if (ua == ub) eq_all++;
                        if (i >= sh && i < sh + 95) continue;
                        ss += (double)ref[i]*ref[i]; sp += (double)res[i]*res[i]; dot += (double)ref[i]*res[i];
                    }
                    double c_out = dot / sqrt(ss * sp);
                    if (c_out > best_cout || eq_all > best_eq) {
                        if (c_out > best_cout) { best_cout = c_out; snprintf(best_tag, sizeof(best_tag), "geom=%d al=%d ip=%d sc=%d", geom, al, ip, sc); }
                        if (eq_all > best_eq) best_eq = eq_all;
                    }
                    if (eq_all >= 10 || c_out > 0.72) {
                        char tag[64]; snprintf(tag, sizeof(tag), "geom=%d al=%d ip=%d sc=%d", geom, al, ip, sc);
                        eval_split(tag, ref, res, sh, 1);
                    }
                }
            }
        }
    }
    printf("Best in sweep: %s -> eq=%d/512, c_out=%+.5f\n", best_tag, best_eq, best_cout);

    /* Also test vDSP_DFT_zop (complex 640-pt DFT!) at geom=0,1,2 and sc=0,1,2,3! */
    printf("\n=== 4. Testing vDSP_DFT_zop (complex N=640) ===\n");
    vDSP_DFT_Setup cfwd = vDSP_DFT_zop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup cinv = vDSP_DFT_zop_CreateSetup(cfwd, N, vDSP_DFT_INVERSE);
    for (int geom = 0; geom < 3; geom++) {
        for (int sc = 0; sc < 3; sc++) {
            float *xr = a64_off(N, 0), *xi = a64_off(N, 0), *Xr = a64_off(N, 0), *Xi = a64_off(N, 0);
            float *hr = a64_off(N, 0), *hi = a64_off(N, 0), *Hr = a64_off(N, 0), *Hi = a64_off(N, 0);
            float *Yr = a64_off(N, 0), *Yi = a64_off(N, 0), *yr = a64_off(N, 0), *yi = a64_off(N, 0);
            size_t xoff = (geom == 2) ? 0 : 128;
            size_t roff = (geom == 1) ? 128 : 0;
            xr[(xoff + sh) % N] = 1.0f;
            hr[geom == 0 ? 522 : 10] = 1.0f;
            vDSP_DFT_Execute(cfwd, xr, xi, Xr, Xi);
            vDSP_DFT_Execute(cfwd, hr, hi, Hr, Hi);
            if (sc == 0) { vDSP_vsmul(Hr, 1, &invN, Hr, 1, N); vDSP_vsmul(Hi, 1, &invN, Hi, 1, N); }
            DSPSplitComplex Xs={Xr,Xi}, Hs={Hr,Hi}, Ys={Yr,Yi};
            vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N, 1);
            if (sc == 1) { vDSP_vsmul(Yr, 1, &invN, Yr, 1, N); vDSP_vsmul(Yi, 1, &invN, Yi, 1, N); }
            vDSP_DFT_Execute(cinv, Yr, Yi, yr, yi);
            if (sc == 2) vDSP_vsmul(yr + roff, 1, &invN, yr + roff, 1, 512);
            char tag[64]; snprintf(tag, sizeof(tag), "zop640 geom=%d sc=%d", geom, sc);
            eval_split(tag, ref, yr + roff, sh, 1);
        }
    }
    vDSP_DFT_DestroySetup(cinv); vDSP_DFT_DestroySetup(cfwd);
    vDSP_DFT_DestroySetup(inv_ind); vDSP_DFT_DestroySetup(inv_sh); vDSP_DFT_DestroySetup(fwd);
    fflush(stdout);
}
"""
(SCRATCH / "step33.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step33.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep33.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep33.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.sweep_convolver_knobs.argtypes = [_fp, _fp, _fp]
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

print("\n>>> Running sweep against Mix=0%, Tukey=0.1988 (cleanest delta[10]) <<<")
lib.sweep_convolver_knobs(ptr(ref0_tk), ptr(ref256_tk), ptr(array.array("f", h_tk)))
print("\n>>> Running sweep against Mix=0%, Tukey=0.0 <<<")
lib.sweep_convolver_knobs(ptr(ref0_t0), ptr(ref256_t0), ptr(array.array("f", h_t0)))
