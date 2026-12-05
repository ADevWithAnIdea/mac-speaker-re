"""Step 99: Extract ALL 12 taps of TP_P18_K[0..11] to EXACT uint32 using exact power-of-2
impulses (ZERO multiplication rounding!), and test ALL convolution realizations on slice 187..190
(the ONLY 71 diffs left in the entire 1,226,268-sample ControlFreakLF!!).
"""
import array
import ctypes
import math
import struct
import subprocess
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

def exact_g_set_from_oracle(sig_L):
    """Return ALL exact uint32 g_inst values whose vDSP_conv(..., w_hs) matches the oracle on frames 235..267."""
    N = len(sig_L)
    inp = oracle.interleave([array.array("f", sig_L), array.array("f", [0.5] * N)])
    out = oracle.run_box("ControlFreakLF", inp, 2, block_size=512, overrides=[("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)])
    gs = [f2u(f32(2.0 * out[f * 2 + 1])) for f in range(235, 267)]
    u0 = min(gs)
    buf_in = array.array("f", [0.0] * (512 + 23))
    buf_out = array.array("f", [0.0] * 512)
    hits = []
    for dg in range(-4, 5):
        gc = u2f(u0 + dg)
        for i in range(len(buf_in)): buf_in[i] = gc
        acc.vDSP_conv(as_f32_ptr(buf_in), 1, as_f32_ptr(w_hs), 1, as_f32_ptr(buf_out), 1, 512, 24)
        if all(f2u(buf_out[f]) == gs[k] for k, f in enumerate(range(235, 267))):
            hits.append(u0 + dg)
    return hits, gs

# Step 1: Pin TP_P18_K[5] using EXACT g_set across 16 diverse A values (including powers of 2!)
cur_p18 = [-0.008985052, 0.016120173, -0.028804940, 0.051531751, -0.110726977, 1.052304268,
            0.148649097, -0.064348511, 0.035940055, -0.021273397, 0.011891911, 0.001849819]
cur_p38 = [-0.020480744, 0.035808526, -0.063027567, 0.109933159, -0.216828023, 0.844061378,
            0.503425050, -0.180230121, 0.096458769, -0.056024095, 0.031711332, -0.031579370]

print("=== 1. PIN TP_P18_K[5] WITH EXACT g_set ===")
As = [1.0, 2.0, 4.0] + [f32(0.85 + j * 0.0913) for j in range(16)]
obs5 = []
for A in As:
    sig = [0.0]*512; sig[200] = A
    gset, _ = exact_g_set_from_oracle(sig)
    obs5.append((A, set(gset)))

for d in range(-4, 5):
    u = f2u(f32(cur_p18[5])) + d
    h = u2f(u)
    ok_f32 = sum(1 for A, gs in obs5 if f2u(f32(T_eff / f32(h * A))) in gs)
    ok_f64 = sum(1 for A, gs in obs5 if f2u(f32(T_eff / (h * A))) in gs)
    print(f"  h=0x{u:08x} ({h:.10f}): ok_f32={ok_f32}/{len(obs5)} ok_f64={ok_f64}/{len(obs5)}")

# Wait: also test if TP=1 computes pk using f64 or f32 T_eff/pk!
# Actually, let's check why ok_f32 might miss 1/19: print any miss for best h!
best_h5 = u2f(0x3f86b1e7)
for A, gs in obs5:
    gp = f2u(f32(T_eff / f32(best_h5 * A)))
    if gp not in gs:
        print(f"    MISS for 0x3f86b1e7: A={A:.6f} (0x{f2u(A):08x}), gp=0x{gp:08x}, gs={[hex(x) for x in sorted(gs)]}")

# Step 2: Pin ALL 12 taps of TP_P18_K[0..11] using exact g_set + BOTH +B and -B (for 0-bias precision!)
# Wait: with A=1.0 at 200 and B=sgn*0.5 at 200+(k-5), check pk = p18[5]*1.0 + p18[k]*B!
# Even better: use 12 different (A, B) pairs where A in {1.0, 1.5, 2.0} and B = sgn * {0.5, 0.25, 0.375, 0.4375}
# Wait: for small taps (|p18[k]| < 0.05), we can make B MUCH BIGGER than A??
# NO! If B > A, then B's own p18[5]*B peak will dominate!
# WAIT A SECOND!! We CAN make B = 0.9 * A (since p18[5]*0.9 < p18[5]*1.0 + |p18[k]|*0.9!!)!
# With B = sgn * 0.9 * A, the sensitivity to p18[k] is 0.9x FULL SCALE!!
# Even better: what about a 1-tap SOLO impulse with A = 200.0?!
# NO, at A=200.0, p18[5]*200 dominates the 74-sample hold window!
# With [A=1.0 at 200, B=sgn*0.95 at 200+(k-5)]:
# At frame 206, Phase 1/8 = p18[5]*1.0 + |p18[k]|*0.95 > 1.0523 > p18[5]*0.95 = 0.9997!!
# So Phase 1/8 at frame 206 ALWAYS WINS!!
print("\n=== 2. EXTRACT ALL 12 TAPS TP_P18_K[0..11] WITH B = sgn * (0.7..0.95) * A ===")
p18_5 = u2f(0x3f86b1e7)
new_p18 = list(cur_p18)
new_p18[5] = p18_5
for k in range(12):
    if k == 5: continue
    sgn = 1.0 if cur_p18[k] >= 0 else -1.0
    obs_k = []
    for A in [1.0, 1.25, 1.5, 2.0]:
        for frac in [0.75, 0.85, 0.90, 0.95]:
            B = f32(sgn * frac * A)
            sig = [0.0]*512; sig[200] = A; sig[200 + (k - 5)] = B
            gset, _ = exact_g_set_from_oracle(sig)
            obs_k.append((A, B, set(gset)))
    # Estimate h_k from all obs
    ests = []
    for A, B, gs in obs_k:
        g_mid = u2f(min(gs))
        pk = T_eff / g_mid
        ests.append((pk - p18_5 * A) / B)
    h_est = sum(ests) / len(ests)
    u0 = f2u(f32(h_est))
    best_f = (-1, u0); best_n = (-1, u0)
    for d in range(-32, 33):
        h = u2f(u0 + d)
        sf = sum(1 for A, B, gs in obs_k if f2u(f32(T_eff / f32(p18_5*A + h*B))) in gs)
        sn = sum(1 for A, B, gs in obs_k if f2u(f32(T_eff / f32(f32(p18_5*A) + f32(h*B)))) in gs)
        if sf > best_f[0]: best_f = (sf, u0 + d)
        if sn > best_n[0]: best_n = (sn, u0 + d)
    cur_u = f2u(f32(cur_p18[k]))
    win_u = best_f[1] if best_f[0] >= best_n[0] else best_n[1]
    new_p18[k] = u2f(win_u)
    print(f"  k={k:2d}: cur=0x{cur_u:08x} ({cur_p18[k]:+.9f}) -> new=0x{win_u:08x} ({new_p18[k]:+.9f}) du={win_u-cur_u:+3d} | fma={best_f[0]}/16 nofma={best_n[0]}/16")

print(f"Sum(new_p18) = {sum(new_p18):.10f} (cur={sum(cur_p18):.10f})")

# Step 3: Test BOTH cur_p18 and new_p18 across ALL convolution modes on slice 187..190 (the 71 diffs!)
c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void test_tp_lim(
    int conv_mode,
    const float *p18_k,
    const float *p38_k,
    const float *in2,
    float *out2,
    size_t n_frames,
    size_t block_size
) {
    union { uint32_t u; float f; } u_tm = { 0x3f7fffd9u };
    const float T_eff = (float)(pow(10.0, -3.0 / 20.0) * (double)u_tm.f);
    const int L = 24, H = 74;

    float tp_phases[4][12];
    float tp_phases_fwd[4][12];
    for (int m = 0; m < 12; m++) {
        tp_phases[0][m] = p18_k[11 - m];
        tp_phases[1][m] = p38_k[11 - m];
        tp_phases[2][m] = p38_k[m];
        tp_phases[3][m] = p18_k[m];
    }
    for (int p = 0; p < 4; p++)
        for (int m = 0; m < 12; m++)
            tp_phases_fwd[p][m] = tp_phases[p][11 - m];

    /* 48-tap interleaved FIR (for conv_mode 4,5) */
    float h48[48];
    for (int m = 0; m < 12; m++) {
        h48[4*m + 0] = tp_phases[0][m];
        h48[4*m + 1] = tp_phases[1][m];
        h48[4*m + 2] = tp_phases[2][m];
        h48[4*m + 3] = tp_phases[3][m];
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

    float *bufL = (float*)malloc(block_size*sizeof(float));
    float *bufR = (float*)malloc(block_size*sizeof(float));
    float *pkb  = (float*)malloc(block_size*sizeof(float));
    float *tp_pad = (float*)malloc((block_size+11)*sizeof(float));
    float *tp_out = (float*)malloc(block_size*sizeof(float));
    float *ghb = (float*)malloc((block_size+L)*sizeof(float));
    float *gsb = (float*)malloc(block_size*sizeof(float));
    float *up4 = (float*)malloc((4*(block_size+11)+48)*sizeof(float));
    float *up4o = (float*)malloc((4*block_size+48)*sizeof(float));

    for (size_t pos = 0; pos < n_frames; pos += block_size) {
        size_t n = (pos + block_size <= n_frames) ? block_size : (n_frames - pos);
        for (size_t i = 0; i < n; i++) {
            bufL[i] = in2[(pos+i)*2];
            bufR[i] = in2[(pos+i)*2+1];
            float al = fabsf(bufL[i]), ar = fabsf(bufR[i]);
            pkb[i] = (al > ar) ? al : ar;
        }
        float *chs[2] = { bufL, bufR };
        for (int c = 0; c < 2; c++) {
            memcpy(tp_pad, tp_hist[c], 11*sizeof(float));
            memcpy(tp_pad + 11, chs[c], n*sizeof(float));
            memcpy(tp_hist[c], tp_pad + n, 11*sizeof(float));
            if (conv_mode == 0) { // vDSP_conv reverse (-1)
                for (int p = 0; p < 4; p++) {
                    vDSP_conv(tp_pad, 1, tp_phases[p] + 11, -1, tp_out, 1, n, 12);
                    for (size_t i = 0; i < n; i++) { float a = fabsf(tp_out[i]); if (a > pkb[i]) pkb[i] = a; }
                }
            } else if (conv_mode == 1) { // vDSP_conv forward (+1) with pre-reversed kernel
                for (int p = 0; p < 4; p++) {
                    vDSP_conv(tp_pad, 1, tp_phases_fwd[p], 1, tp_out, 1, n, 12);
                    for (size_t i = 0; i < n; i++) { float a = fabsf(tp_out[i]); if (a > pkb[i]) pkb[i] = a; }
                }
            } else if (conv_mode == 2) { // scalar FMA m=0..11
                for (int p = 0; p < 4; p++) {
                    for (size_t i = 0; i < n; i++) {
                        float acc = 0.0f;
                        for (int m = 0; m < 12; m++) acc = fmaf(tp_phases[p][m], tp_pad[11+i-m], acc);
                        float a = fabsf(acc); if (a > pkb[i]) pkb[i] = a;
                    }
                }
            } else if (conv_mode == 3) { // scalar FMA m=11..0
                for (int p = 0; p < 4; p++) {
                    for (size_t i = 0; i < n; i++) {
                        float acc = 0.0f;
                        for (int m = 11; m >= 0; m--) acc = fmaf(tp_phases[p][m], tp_pad[11+i-m], acc);
                        float a = fabsf(acc); if (a > pkb[i]) pkb[i] = a;
                    }
                }
            } else if (conv_mode == 4) { // scalar no-FMA m=0..11
                for (int p = 0; p < 4; p++) {
                    for (size_t i = 0; i < n; i++) {
                        float acc = 0.0f;
                        for (int m = 0; m < 12; m++) acc = acc + tp_phases[p][m] * tp_pad[11+i-m];
                        float a = fabsf(acc); if (a > pkb[i]) pkb[i] = a;
                    }
                }
            } else if (conv_mode == 5) { // double dot product
                for (int p = 0; p < 4; p++) {
                    for (size_t i = 0; i < n; i++) {
                        double acc = 0.0;
                        for (int m = 0; m < 12; m++) acc += (double)tp_phases[p][m] * (double)tp_pad[11+i-m];
                        float a = fabsf((float)acc); if (a > pkb[i]) pkb[i] = a;
                    }
                }
            } else if (conv_mode == 6) { // 48-tap 4x zero-stuffed vDSP_conv
                memset(up4, 0, (4*(n+11)+8)*sizeof(float));
                for (size_t i = 0; i < n + 11; i++) up4[4*i + 3] = tp_pad[i];
                vDSP_conv(up4, 1, h48 + 47, -1, up4o, 1, 4*n, 48);
                for (size_t i = 0; i < n; i++) {
                    for (int p = 0; p < 4; p++) {
                        float a = fabsf(up4o[4*i + p]); if (a > pkb[i]) pkb[i] = a;
                    }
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
    free(bufL); free(bufR); free(pkb); free(tp_pad); free(tp_out); free(ghb); free(gsb); free(up4); free(up4o);
}
"""
c_p = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step99_tp.c"
so_p = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step99_tp.dylib"
with open(c_p, "w") as f: f.write(c_code)
subprocess.check_call(["clang", "-O2", "-shared", "-fPIC", "-framework", "Accelerate", "-lm", c_p, "-o", so_p])
lib99 = ctypes.CDLL(so_p)
lib99.test_tp_lim.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]

print("\n=== 3. TEST ALL CONVOLUTION MODES & TAPS ON SLICE 187..190 (71 DIFFS) ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs = oracle.deinterleave(tone3, 4)
lf_in = oracle.interleave([chs[0], chs[1]])
st_f = 187 * 512; en_f = 190 * 512
sub_in = lf_in[st_f*2:en_f*2]
ref = oracle.run_box("ControlFreakLF", sub_in, 2, block_size=512, overrides=[("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)])

p38_arr = array.array("f", cur_p38)
for tname, p18_list in [("cur_p18", cur_p18), ("new_p18", new_p18)]:
    p18_arr = array.array("f", p18_list)
    for cm, cname in [(0,"vDSP_rev"), (1,"vDSP_fwd"), (2,"fma_0..11"), (3,"fma_11..0"), (4,"nofma_0..11"), (5,"f64_dot"), (6,"48tap_4x")]:
        out = array.array("f", [0.0]*len(sub_in))
        lib99.test_tp_lim(cm, as_f32_ptr(p18_arr), as_f32_ptr(p38_arr), as_f32_ptr(sub_in), as_f32_ptr(out), en_f - st_f, 512)
        c = oracle.compare_f32(ref, out)
        print(f"  {tname:8s} {cname:11s}: diffs={c['diffs']:3d}, max_ulp={c['max_ulp']}, SNR={c['snr_db']:.2f} dB")
