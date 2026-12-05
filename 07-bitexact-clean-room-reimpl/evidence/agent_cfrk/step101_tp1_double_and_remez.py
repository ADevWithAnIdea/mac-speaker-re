"""Step 101:
1) Check exact pk_oracle(A) for A = 1.4891 + dA (-4..+11) to confirm double vs float32 taps!
2) Extract TP_P18_K[0..11] to 9-digit double precision (zero vDSP_conv bias!) and check DC sum = 1.0841481914!
3) Test extracted double taps (and f32-rounded taps) with f64_dot and vDSP_conv on slice 187..190 (71 diffs)!
"""
import array
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
acc.vDSP_conv.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t, ctypes.c_size_t]

T_eff = f32(pow(10.0, -3.0 / 20.0) * u2f(0x3f7fffd9))
sw = sum(math.sin(math.pi * (k + 1) / 25.0) for k in range(24))
inv_sw = f32(1.0 / sw)
w_hs = array.array("f", [f32(f32(math.sin(math.pi * (k + 1) / 25.0)) * inv_sw) for k in range(24)])
w_hs_end = ctypes.cast(ctypes.addressof(ctypes.c_float.from_buffer(w_hs)) + 23 * 4, ctypes.POINTER(ctypes.c_float))

def exact_pk_interval(sig_L):
    """Return exact [pk_lo, pk_hi] in float32 matching oracle TP=1 g_sm[235..267] via exact vDSP_conv!"""
    inp = oracle.interleave([array.array("f", sig_L), array.array("f", [0.5]*512)])
    out = oracle.run_box("ControlFreakLF", inp, 2, block_size=512, overrides=[("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)])
    gs = [f2u(f32(2.0 * out[f * 2 + 1])) for f in range(235, 267)]
    u0 = min(gs)
    buf_in = array.array("f", [0.0]*(512+23)); buf_out = array.array("f", [0.0]*512)
    g_hits = []
    for dg in range(-4, 5):
        gc = u2f(u0+dg)
        for i in range(len(buf_in)): buf_in[i] = gc
        acc.vDSP_conv(as_f32_ptr(buf_in), 1, w_hs_end, -1, as_f32_ptr(buf_out), 1, 512, 24)
        if all(f2u(buf_out[f]) == gs[k] for k, f in enumerate(range(235, 267))):
            g_hits.append(u0 + dg)
    # Convert g_hits to exact float32 pk_hits (such that f32(T_eff / pk) in g_hits)
    g_set = set(g_hits)
    pk0 = f2u(f32(T_eff / u2f(g_hits[0])))
    pk_hits = [pk0 + d for d in range(-12, 13) if f2u(f32(T_eff / u2f(pk0 + d))) in g_set]
    return min(pk_hits), max(pk_hits), g_hits

# 1. Pin h5 to 9 digits using 32 values of A across [0.85, 3.5]!
print("=== 1. PIN h5 TO 9+ DIGITS (EXACT INTERVAL INTERSECTION) ===")
h5_lo, h5_hi = 0.0, 10.0
obs5 = []
for j in range(32):
    A = f32(0.85 + j * 0.0831)
    p_lo, p_hi, _ = exact_pk_interval([0.0]*200 + [A] + [0.0]*311)
    obs5.append((A, p_lo, p_hi))
    # pk_exact in [u2f(p_lo) - 0.5 ulp, u2f(p_hi) + 0.5 ulp]
    ulp_lo = 0.5 * (u2f(p_lo) - u2f(p_lo - 1))
    ulp_hi = 0.5 * (u2f(p_hi + 1) - u2f(p_hi))
    h5_lo = max(h5_lo, (u2f(p_lo) - ulp_lo) / A)
    h5_hi = min(h5_hi, (u2f(p_hi) + ulp_hi) / A)
print(f"  h5 in [{h5_lo:.11f}, {h5_hi:.11f}] (width = {h5_hi - h5_lo:.3e})")
print(f"  0x3f86b1e7 = {u2f(0x3f86b1e7):.11f}, 0x3f86b1e8 = {u2f(0x3f86b1e8):.11f}")
h5_mid = 0.5 * (h5_lo + h5_hi)
ok_mid = sum(1 for A, plo, phi in obs5 if plo <= f2u(f32(h5_mid * A)) <= phi)
ok_e8  = sum(1 for A, plo, phi in obs5 if plo <= f2u(f32(u2f(0x3f86b1e8) * A)) <= phi)
ok_e7  = sum(1 for A, plo, phi in obs5 if plo <= f2u(f32(u2f(0x3f86b1e7) * A)) <= phi)
print(f"  Exact match on 32 A's: h5_mid={ok_mid}/32, 0x3f86b1e8={ok_e8}/32, 0x3f86b1e7={ok_e7}/32")

# 2. Extract ALL 12 taps TP_P18_K[0..11] to 9-digit double interval!
print("\n=== 2. EXTRACT ALL 12 TAPS TP_P18_K[0..11] VIA INTERVAL INTERSECTION ===")
cur_p18 = [-0.008985052, 0.016120173, -0.028804940, 0.051531751, -0.110726977, 1.052304268,
            0.148649097, -0.064348511, 0.035940055, -0.021273397, 0.011891911, 0.001849819]
cur_p38 = [-0.020480744, 0.035808526, -0.063027567, 0.109933159, -0.216828023, 0.844061378,
            0.503425050, -0.180230121, 0.096458769, -0.056024095, 0.031711332, -0.031579370]

ex_p18_d = list(cur_p18)
ex_p18_d[5] = h5_mid
for k in range(12):
    if k == 5: continue
    if k == 6: sgn = 1.0; fracs = [0.22, 0.28, 0.34, 0.40]
    elif k == 4: sgn = -1.0; fracs = [0.60, 0.70, 0.80, 0.88]
    else: sgn = 1.0 if cur_p18[k] >= 0 else -1.0; fracs = [0.70, 0.80, 0.88, 0.94]
    lo, hi = -10.0, 10.0
    for A in [1.0, 1.25, 1.5, 2.0]:
        for frac in fracs:
            B = f32(sgn * frac * A)
            sig = [0.0]*512; sig[200] = A; sig[200 + (k - 5)] = B
            plo, phi, _ = exact_pk_interval(sig)
            ulp_lo = 0.5 * (u2f(plo) - u2f(plo - 1))
            ulp_hi = 0.5 * (u2f(phi + 1) - u2f(phi))
            v1 = (u2f(plo) - ulp_lo - h5_mid * A) / B
            v2 = (u2f(phi) + ulp_hi - h5_mid * A) / B
            lo = max(lo, min(v1, v2))
            hi = min(hi, max(v1, v2))
    mid = 0.5 * (lo + hi)
    ex_p18_d[k] = mid
    print(f"  k={k:2d}: [{lo:+.10f}, {hi:+.10f}] (w={hi-lo:+.2e}) mid={mid:+.10f} (cur={cur_p18[k]:+.10f}, diff={mid-cur_p18[k]:+.2e})")

print(f"Sum(ex_p18_d) = {sum(ex_p18_d):.10f} (DC probe = 1.0841481914, diff = {sum(ex_p18_d)-1.0841481914:+.2e})")

# 3. Also test exact double-precision convolution on slice 187..190!
import subprocess
c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void test_tp_lim_d(
    int mode,
    const double *p18_k,
    const double *p38_k,
    const float *in2,
    float *out2,
    size_t n_frames,
    size_t block_size
) {
    union { uint32_t u; float f; } u_tm = { 0x3f7fffd9u };
    const float T_eff = (float)(pow(10.0, -3.0 / 20.0) * (double)u_tm.f);
    const int L = 24, H = 74;
    double tp_p[4][12];
    float tp_pf[4][12];
    for (int m = 0; m < 12; m++) {
        tp_p[0][m] = p18_k[11 - m];
        tp_p[1][m] = p38_k[11 - m];
        tp_p[2][m] = p38_k[m];
        tp_p[3][m] = p18_k[m];
        for (int p = 0; p < 4; p++) tp_pf[p][m] = (float)tp_p[p][m];
    }
    float w_hs[24];
    double sw = 0.0;
    for (int k = 0; k < L; k++) sw += sin(M_PI * (double)(k + 1) / (double)(L + 1));
    float inv_sw = (float)(1.0 / sw);
    for (int k = 0; k < L; k++) w_hs[k] = (float)sin(M_PI * (double)(k + 1) / (double)(L + 1)) * inv_sw;

    float tp_hist[2][11] = {{0}};
    float lim_delay[2][24] = {{0}};
    int lim_dpos = 0;
    float g_ring[74]; for (int i = 0; i < H; i++) g_ring[i] = 1.0f;
    int g_pos = 0;
    float g_hist[23]; for (int i = 0; i < L - 1; i++) g_hist[i] = 1.0f;
    int idle = 0;
    float bufL[512], bufR[512], pkb[512], tp_pad[523], tp_out[512], ghb[536], gsb[512];
    double tp_pad_d[523], tp_out_d[512];

    for (size_t pos = 0; pos < n_frames; pos += block_size) {
        size_t n = (pos + block_size <= n_frames) ? block_size : (n_frames - pos);
        for (size_t i = 0; i < n; i++) {
            bufL[i] = in2[(pos+i)*2]; bufR[i] = in2[(pos+i)*2+1];
            float al = fabsf(bufL[i]), ar = fabsf(bufR[i]);
            pkb[i] = (al > ar) ? al : ar;
        }
        float *chs[2] = { bufL, bufR };
        for (int c = 0; c < 2; c++) {
            memcpy(tp_pad, tp_hist[c], 11*sizeof(float));
            memcpy(tp_pad + 11, chs[c], n*sizeof(float));
            memcpy(tp_hist[c], tp_pad + n, 11*sizeof(float));
            if (mode == 0) { // vDSP_convD
                for (size_t i = 0; i < n + 11; i++) tp_pad_d[i] = (double)tp_pad[i];
                for (int p = 0; p < 4; p++) {
                    vDSP_convD(tp_pad_d, 1, tp_p[p] + 11, -1, tp_out_d, 1, n, 12);
                    for (size_t i = 0; i < n; i++) { float a = fabsf((float)tp_out_d[i]); if (a > pkb[i]) pkb[i] = a; }
                }
            } else if (mode == 1) { // vDSP_conv f32
                for (int p = 0; p < 4; p++) {
                    vDSP_conv(tp_pad, 1, tp_pf[p] + 11, -1, tp_out, 1, n, 12);
                    for (size_t i = 0; i < n; i++) { float a = fabsf(tp_out[i]); if (a > pkb[i]) pkb[i] = a; }
                }
            }
        }
        int any_act = 0;
        memcpy(ghb, g_hist, (L-1)*sizeof(float));
        for (size_t i = 0; i < n; i++) {
            float pk = pkb[i];
            float gi = (pk > T_eff) ? (T_eff / pk) : 1.0f;
            g_ring[g_pos++] = gi; if (g_pos == H) g_pos = 0;
            float gm = 1.0f;
            for (int k = 0; k < H; k++) if (g_ring[k] < gm) gm = g_ring[k];
            if (gm < 1.0f) any_act = 1;
            ghb[L-1+i] = gm;
        }
        memcpy(g_hist, ghb + n, (L-1)*sizeof(float));
        int run_c = 1;
        if (any_act) idle = 1; else if (idle >= 2) run_c = 0; else idle++;
        if (run_c) vDSP_conv(ghb, 1, w_hs + L - 1, -1, gsb, 1, n, L);
        for (size_t i = 0; i < n; i++) {
            float oL = lim_delay[0][lim_dpos], oR = lim_delay[1][lim_dpos];
            lim_delay[0][lim_dpos] = bufL[i]; lim_delay[1][lim_dpos] = bufR[i];
            if (++lim_dpos == L) lim_dpos = 0;
            float g = run_c ? gsb[i] : 1.0f;
            out2[(pos+i)*2+0] = oL * g;
            out2[(pos+i)*2+1] = oR * g;
        }
    }
}
"""
cp = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step101_tpd.c"
sp = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step101_tpd.dylib"
with open(cp, "w") as f: f.write(c_code)
subprocess.check_call(["clang", "-O2", "-shared", "-fPIC", "-framework", "Accelerate", "-lm", cp, "-o", sp])
lib101 = ctypes.CDLL(sp)
lib101.test_tp_lim_d.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs = oracle.deinterleave(tone3, 4)
lf_in = oracle.interleave([chs[0], chs[1]])
st_f = 187 * 512; en_f = 190 * 512
sub_in = lf_in[st_f*2:en_f*2]
ref = oracle.run_box("ControlFreakLF", sub_in, 2, block_size=512, overrides=[("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)])

print("\n=== 3. TEST EXTRACTED DOUBLE TAPS ON SLICE 187..190 (71 DIFFS) ===")
p18_d = (ctypes.c_double * 12)(*ex_p18_d)
p38_d = (ctypes.c_double * 12)(*cur_p38)
for m, mn in [(0, "vDSP_convD"), (1, "vDSP_conv_f32")]:
    out = array.array("f", [0.0]*len(sub_in))
    lib101.test_tp_lim_d(m, p18_d, p38_d, as_f32_ptr(sub_in), as_f32_ptr(out), en_f - st_f, 512)
    print("  " + oracle.fmt_cmp(mn, oracle.compare_f32(ref, out)))
