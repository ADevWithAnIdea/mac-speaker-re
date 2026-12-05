"""Step 72:
1) Crack exact closed-form window of OS1_HALF[0..24] (Kaiser beta? Gaussian? Dolph-Chebyshev?)
   and test HF flavor=0 os=1 impulse & HF sat_only os=1 de=0!
2) Test 3-tier biquad, TDF-II FMA, and 20*log10 variants on ALL 20 exact S_ref targets!
3) Check DeEsser peaking variants (0, pi/3, 2pi/3 vs 0, w0, pi vs bilinear/RBJ) on flavor=0 & HF de=12!
"""
import array
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32, prim

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

# =========================================================================
# 1. CRACK EXACT CLOSED-FORM FORMULA OF OS1_HALF[0..24]!!
# =========================================================================
print("=== 1. CRACK EXACT CLOSED-FORM FORMULA OF OS1_HALF[0..24] ===")
def bessel_i0(x):
    s = 1.0; term = 1.0
    for k in range(1, 40):
        term *= (x * 0.5 / k) ** 2
        s += term
        if term < 1e-16 * s: break
    return s

OS1_init = [
     0.374997892,  0.291651887,  0.108866543, -0.037677728, -0.069645427,
    -0.019767308,  0.027728625,  0.027784864, -0.000000194, -0.016353281,
    -0.009512241,  0.003869603,  0.007495039,  0.002090568, -0.002760333,
    -0.002519616, -0.000000064,  0.001131516,  0.000551591, -0.000182269,
    -0.000275679, -0.000057161,  0.000052375,  0.000029731,  0.000000000,
]

def kaiser_sinc(beta, fc_norm=0.375, norm_dc=True, half_n=24):
    i0b = bessel_i0(beta)
    h = []
    for n in range(half_n + 1):
        t = n / float(half_n)
        w = bessel_i0(beta * math.sqrt(max(0.0, 1.0 - t*t))) / i0b
        s = fc_norm if n == 0 else math.sin(math.pi * fc_norm * n) / (math.pi * n)
        h.append(w * s)
    if norm_dc:
        dc = h[0] + 2.0 * sum(h[1:])
        h = [v / dc for v in h]
    return h

# Fine grid search beta in [7.0, 11.0]!
best_b = (1e9, 0.0)
for bi in range(7000, 11001):
    beta = bi / 1000.0
    h = kaiser_sinc(beta, 0.375, norm_dc=True)
    err = max(abs(h[n] - OS1_init[n]) for n in range(25))
    if err < best_b[0]: best_b = (err, beta)
print(f"  Best Kaiser(N=49, fc=0.375, DC-norm): beta={best_b[1]:.4f}, max_tap_err={best_b[0]:.3e}")

# Also test Kaiser with half_n=25 (so w[24] != 0, though sinc(24)=0!) and Gaussian window exp(-0.5*(n/sigma)^2)!
best_b25 = (1e9, 0.0)
for bi in range(7000, 12001):
    beta = bi / 1000.0
    i0b = bessel_i0(beta)
    h = []
    for n in range(25):
        t = n / 25.0
        w = bessel_i0(beta * math.sqrt(max(0.0, 1.0 - t*t))) / i0b
        s = 0.375 if n == 0 else math.sin(math.pi * 0.375 * n) / (math.pi * n)
        h.append(w * s)
    dc = h[0] + 2.0 * sum(h[1:])
    h = [v / dc for v in h]
    err = max(abs(h[n] - OS1_init[n]) for n in range(25))
    if err < best_b25[0]: best_b25 = (err, beta)
print(f"  Best Kaiser(N=51->49, fc=0.375, DC-norm): beta={best_b25[1]:.4f}, max_tap_err={best_b25[0]:.3e}")

# Test Gaussian window exp(-0.5 * (n / sigma)^2) and Blackman-Harris / Nuttall / Kaiser-Bessel!
best_g = (1e9, 0.0)
for si in range(5000, 12001):
    sig = si / 1000.0
    h = [math.exp(-0.5*(n/sig)**2) * (0.375 if n==0 else math.sin(math.pi*0.375*n)/(math.pi*n)) for n in range(25)]
    dc = h[0] + 2.0 * sum(h[1:])
    h = [v / dc for v in h]
    err = max(abs(h[n] - OS1_init[n]) for n in range(25))
    if err < best_g[0]: best_g = (err, sig)
print(f"  Best Gaussian(fc=0.375, DC-norm): sigma={best_g[1]:.4f}, max_tap_err={best_g[0]:.3e}")

# Compare best Kaiser vs OS1_init on flavor=0 os=1 impulse!
imp = array.array("f", [0.0]*(512*2))
imp[64*2] = 0.5; imp[64*2+1] = 0.5
ov_os0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0)]
ref_os = oracle.run_box("ControlFreakHF", imp, 2, block_size=512, overrides=ov_os0)

for label, beta in [("Kaiser_best", best_b[1]), ("Kaiser_9.4", 9.4), ("Kaiser_9.42", 9.42), ("Kaiser_9.424778(3pi)", 3.0*math.pi), ("Kaiser_9.5", 9.5), ("Kaiser_9.0", 9.0)]:
    for norm_dc in [True, False]:
        h_half = kaiser_sinc(beta, 0.375, norm_dc=norm_dc)
        # Fine check against ref_os[88*2] (lag 0) and ref_os[87*2] (lag -1) and max diff across all 512!
        filt = array.array("f", [f32(h_half[abs(i - 24)]) for i in range(49)])
        # Run 2x upsample + 2x downsample via vDSP_conv (same as stage09_cfrk.c)
        os_in = array.array("f", [0.0]*(48 + 1024))
        os_in[48 + 2*64] = f32(2.0 * f32(0.5 * f32(1.0 + f32(1e-6))))
        os_mid = array.array("f", [0.0]*(48 + 1024))
        prim.mac_conv_vdsp(as_f32_ptr(os_in), len(os_in), as_f32_ptr(filt), 49, as_f32_ptr(os_mid), 1024)
        # Wait: mac_conv_vdsp puts output at os_mid[0..1023], we need 48 zeros before it!
        os_mid2 = array.array("f", [0.0]*48 + list(os_mid[:1024]))
        os_out = array.array("f", [0.0]*1024)
        prim.mac_conv_vdsp(as_f32_ptr(os_mid2), len(os_mid2), as_f32_ptr(filt), 49, as_f32_ptr(os_out), 1024)
        inv_s = f32(1.0 / f32(1.0 + f32(1e-6)))
        pred = array.array("f", [0.0]*(512*2))
        for i in range(24, 512):
            v = f32(os_out[2*i] * inv_s)
            pred[i*2] = v; pred[i*2+1] = v
        c = oracle.compare_f32(ref_os, pred)
        if c["snr_db"] > 120.0:
            print(f"  {label:22s} dc={int(norm_dc)}: {oracle.fmt_cmp('', c)}")

# Fine-optimize beta directly against ref_os impulse response!
best_k_imp = (1e9, 0.0, False)
for norm_dc in [True, False]:
    # Coarse then fine
    b_lo, b_hi = 8.5, 10.5
    for step in [0.01, 0.001, 0.0001, 0.00001]:
        b_best = b_lo; e_best = 1e9
        b = b_lo
        while b <= b_hi + 1e-12:
            h_half = kaiser_sinc(b, 0.375, norm_dc=norm_dc)
            # Fast lag-0..12 check!
            y0 = h_half[0]**2 + 2*sum(v*v for v in h_half[1:])
            y1 = sum(h_half[abs(j)] * h_half[abs(j - 2)] for j in range(-24, 25) if abs(j - 2) <= 24)
            y2 = sum(h_half[abs(j)] * h_half[abs(j - 4)] for j in range(-24, 25) if abs(j - 4) <= 24)
            err = abs(y0 - ref_os[88*2]) + abs(y1 - ref_os[89*2]) + abs(y2 - ref_os[90*2])
            if err < e_best: e_best = err; b_best = b
            b += step
        b_lo, b_hi = b_best - 2*step, b_best + 2*step
    print(f"  Fine-fit Kaiser (norm_dc={norm_dc}): beta={b_best:.6f}, sum_err={e_best:.3e}")
    # Check full 512-frame impulse comparison!
    h_half = kaiser_sinc(b_best, 0.375, norm_dc=norm_dc)
    filt = array.array("f", [f32(h_half[abs(i - 24)]) for i in range(49)])
    os_in = array.array("f", [0.0]*(48 + 1024))
    os_in[48 + 2*64] = f32(2.0 * f32(0.5 * f32(1.0 + f32(1e-6))))
    os_mid = array.array("f", [0.0]*1024)
    prim.mac_conv_vdsp(as_f32_ptr(os_in), len(os_in), as_f32_ptr(filt), 49, as_f32_ptr(os_mid), 1024)
    os_mid2 = array.array("f", [0.0]*48 + list(os_mid))
    os_out = array.array("f", [0.0]*1024)
    prim.mac_conv_vdsp(as_f32_ptr(os_mid2), len(os_mid2), as_f32_ptr(filt), 49, as_f32_ptr(os_out), 1024)
    inv_s = f32(1.0 / f32(1.0 + f32(1e-6)))
    pred = array.array("f", [0.0]*(512*2))
    for i in range(24, 512):
        v = f32(os_out[2*i] * inv_s)
        pred[i*2] = v; pred[i*2+1] = v
    print(f"    -> Full 512 impulse: {oracle.fmt_cmp('', oracle.compare_f32(ref_os, pred))}")

# =========================================================================
# 2. CHECK 3-TIER BIQUAD ON ALL 20 S_ref TARGETS (VIA FAST C OR PYTHON)!
# =========================================================================
print("\n=== 2. CHECK 3-TIER BIQUAD & SCALAR TDF-II ON ALL 20 S_ref TARGETS ===")
# Let's check ONLY LF (6144 frames) and HF (203*512 = 103936 frames) with 3-tier biquad using a tiny C helper!
import subprocess, tempfile
c_code = r"""
#include <math.h>
#include <stddef.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
typedef struct { float b0,b1,b2,a1,a2,H[8],C1[8],C2[8],z1,z2; } Bq;
static void bq_init(Bq *bq, float b0, float b1, float b2, float a1, float a2) {
    bq->b0=b0; bq->b1=b1; bq->b2=b2; bq->a1=a1; bq->a2=a2; bq->z1=0; bq->z2=0;
    double hd[8],C1d[8],C2d[8],z1d=0,z2d=0;
    for(int i=0;i<8;i++){double xi=(i==0)?1.0:0.0;double o=b0*xi+z1d;z1d=b1*xi-a1*o+z2d;z2d=b2*xi-a2*o;hd[i]=o;}
    C1d[0]=1; C1d[1]=-a1; C2d[0]=0; C2d[1]=1;
    for(int i=2;i<8;i++){C1d[i]=-a1*C1d[i-1]-a2*C1d[i-2]; C2d[i]=-a1*C2d[i-1]-a2*C2d[i-2];}
    for(int i=0;i<8;i++){bq->H[i]=(float)hd[i]; bq->C1[i]=(float)C1d[i]; bq->C2[i]=(float)C2d[i];}
}
void run_3tier(const float *x, float *y, size_t n, const double *c15) {
    Bq bq[3];
    for(int s=0;s<3;s++) bq_init(&bq[s], (float)c15[s*5], (float)c15[s*5+1], (float)c15[s*5+2], (float)c15[s*5+3], (float)c15[s*5+4]);
    memcpy(y, x, n*sizeof(float));
    for(int s=0;s<3;s++){
        Bq *b=&bq[s]; float z1=0,z2=0;
        for(size_t i=0;i+8<=n;i+=8){
            float xb[8]; memcpy(xb,y+i,32); float *yb=y+i;
            for(int k=0;k<4;k++){float a=b->H[k]*xb[0]; for(int j=1;j<=k;j++) a=fmaf(b->H[k-j],xb[j],a); a=fmaf(b->C1[k],z1,a); a=fmaf(b->C2[k],z2,a); yb[k]=a;}
            for(int k=4;k<8;k++){float A=b->H[k]*xb[0]; A=fmaf(b->H[k-1],xb[1],A); A=fmaf(b->H[k-2],xb[2],A); A=fmaf(b->H[k-3],xb[3],A); A=fmaf(b->C1[k],z1,A); float B=b->H[k-4]*xb[4]; B=fmaf(b->C2[k],z2,B); if(k>=5)B=fmaf(b->H[k-5],xb[5],B); if(k>=6)B=fmaf(b->H[k-6],xb[6],B); if(k>=7)B=fmaf(b->H[k-7],xb[7],B); yb[k]=A+B;}
            z1=fmaf(-b->a1,yb[7],fmaf(-b->a2,yb[6],fmaf(b->b1,xb[7],b->b2*xb[6])));
            z2=fmaf(-b->a2,yb[7],b->b2*xb[7]);
        }
    }
}
void run_tdf2(const float *x, float *y, size_t n, const double *c15) {
    memcpy(y, x, n*sizeof(float));
    for(int s=0;s<3;s++){
        float b0=(float)c15[s*5],b1=(float)c15[s*5+1],b2=(float)c15[s*5+2],a1=(float)c15[s*5+3],a2=(float)c15[s*5+4];
        float z1=0,z2=0;
        for(size_t i=0;i<n;i++){float xi=y[i]; float o=fmaf(b0,xi,z1); z1=fmaf(-a1,o,fmaf(b1,xi,z2)); z2=fmaf(b2,xi,-a2*o); y[i]=o;}
    }
}
"""
so_path = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tmp_bq.dylib"
c_path  = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tmp_bq.c"
with open(c_path, "w") as f: f.write(c_code)
subprocess.run(["clang", "-O2", "-shared", "-fPIC", "-o", so_path, c_path, "-lm"], check=True)
lib = ctypes.CDLL(so_path)
for fn in (lib.run_3tier, lib.run_tdf2):
    fn.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.POINTER(ctypes.c_double)]

LF_REFS = {8: 0x3f7c9077, 9: 0x3f598262, 10: 0x3f3c5ae7, 11: 0x3f2453bf}
HF_REFS = {
    187: 0x3f173d43, 188: 0x3f1f9ace, 189: 0x3f27bc12, 190: 0x3f325646,
    191: 0x3f3b6081, 192: 0x3f42eec1, 193: 0x3f48aa2b, 194: 0x3f4bc866,
    195: 0x3f4d09cd, 196: 0x3f4bb6c8, 197: 0x3f4966c6, 198: 0x3f46bb03,
    199: 0x3f43c3da, 200: 0x3f40f97e, 201: 0x3f3d1dcf, 202: 0x3f3a5c4a,
}
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
L_lf = chs_in[0][:12*512]; R_lf = chs_in[1][:12*512]
L_hf = chs_in[2][:203*512]; R_hf = chs_in[3][:203*512]

c15_list = []
for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
    K = math.tan(math.pi * fc / 48000.0); K2 = K*K
    for s in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
        d = 1.0 + c*K + K2
        b0 = (K2 if is_lp else 1.0) / d
        b1 = (2.0 if is_lp else -2.0) * b0
        a1 = 2.0 * (K2 - 1.0) / d
        a2 = (1.0 - c*K + K2) / d
        c15_list.extend([b0, b1, b0, a1, a2])
c15 = (ctypes.c_double * 15)(*c15_list)
S_safe = f32(1.0 + f32(1e-6))

for fname, fn in [("3tier", lib.run_3tier), ("tdf2_fma", lib.run_tdf2)]:
    def filt_c(arr):
        xa = array.array("f", arr); ya = array.array("f", [0.0]*len(arr))
        fn(as_f32_ptr(xa), as_f32_ptr(ya), len(arr), c15)
        return ya
    bLl, bRl = filt_c(L_lf), filt_c(R_lf)
    bLh, bRh = filt_c(L_hf), filt_c(R_hf)
    errs = []
    for L, R, bL, bR, refs in [(L_lf, R_lf, bLl, bRl, LF_REFS), (L_hf, R_hf, bLh, bRh, HF_REFS)]:
        D = 0.0; n = 512; r_d = math.exp(-n / 4800.0)
        for blk in range(max(refs.keys()) + 1):
            st = blk * n
            ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+n))
            eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+n))
            rf = math.sqrt(ef / (2*n)); rb = math.sqrt(eb / (2*n))
            d_blk = 20.0 * math.log10(rb / (rf + 1e-6) + 1e-6)
            D = r_d * D + (1.0 - r_d) * d_blk
            if blk in refs:
                s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
                sv = f32(pow(10.0, s_db / 20.0) * float(S_safe))
                errs.append(f2u(sv) - refs[blk])
    nz = sum(1 for e in errs if e != 0)
    print(f"  {fname:10s}: nz={nz:2d}/20 max={max(abs(e) for e in errs):2d} | LF={errs[:4]} | HF[:8]={errs[4:12]}")
