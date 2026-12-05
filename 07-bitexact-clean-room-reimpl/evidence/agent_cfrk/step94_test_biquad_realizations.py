"""Step 94: TEST HYPOTHESIS — is the +-7 udB noise on step93 literally biquad realization
(vDSP_biquad vs 3-tier LsmBiquad vs TDF-II vs DF-I vs DF-II vs vDSP_biquadD) on the 0.5 -> 0.011 7kHz HPF?!
Compile a tiny C helper testing ALL biquad realizations + section orders + coeff precision on step93 j=0..15!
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

c_code = r"""
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <Accelerate/Accelerate.h>

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
} LsmBq;

static void lsm_init(LsmBq *q, float b0, float b1, float b2, float a1, float a2) {
    q->b0 = b0; q->b1 = b1; q->b2 = b2; q->a1 = a1; q->a2 = a2;
    double db0 = (double)b0, db1 = (double)b1, db2 = (double)b2;
    double da1 = (double)a1, da2 = (double)a2;
    double h[8], c1[8], c2[8];
    for (int k = 0; k < 8; k++) {
        if (k == 0) { h[k] = db0; c1[k] = 1.0; c2[k] = 0.0; }
        else if (k == 1) { h[k] = db1 - da1 * h[0]; c1[k] = -da1; c2[k] = 1.0; }
        else {
            h[k]  = (k == 2 ? db2 : 0.0) - da1 * h[k-1] - da2 * h[k-2];
            c1[k] = -da1 * c1[k-1] - da2 * c1[k-2];
            c2[k] = -da1 * c2[k-1] - da2 * c2[k-2];
        }
        q->H[k] = (float)h[k]; q->C1[k] = (float)c1[k]; q->C2[k] = (float)c2[k];
    }
    q->z1 = 0.0f; q->z2 = 0.0f;
}

static void lsm_proc(LsmBq *q, const float *in, float *out, size_t n) {
    float z1 = q->z1, z2 = q->z2;
    const float *H = q->H, *C1 = q->C1, *C2 = q->C2;
    const float b0 = q->b0, b1 = q->b1, b2 = q->b2, a1 = q->a1, a2 = q->a2;
    size_t i = 0;
    if (n >= 8) {
        for (; i + 8 <= n; i += 8) {
            float x0 = in[i+0], x1 = in[i+1], x2 = in[i+2], x3 = in[i+3];
            float x4 = in[i+4], x5 = in[i+5], x6 = in[i+6], x7 = in[i+7];
            float y0 = fmaf(C2[0], z2, fmaf(C1[0], z1, H[0]*x0));
            float y1 = fmaf(C2[1], z2, fmaf(C1[1], z1, fmaf(H[0], x1, H[1]*x0)));
            float y2 = fmaf(C2[2], z2, fmaf(C1[2], z1, fmaf(H[0], x2, fmaf(H[1], x1, H[2]*x0))));
            float y3 = fmaf(C2[3], z2, fmaf(C1[3], z1, fmaf(H[0], x3, fmaf(H[1], x2, fmaf(H[2], x1, H[3]*x0)))));
            float A4 = fmaf(C1[4], z1, fmaf(H[1], x3, fmaf(H[2], x2, fmaf(H[3], x1, H[4]*x0))));
            float B4 = fmaf(C2[4], z2, H[0]*x4);
            float y4 = A4 + B4;
            float A5 = fmaf(C1[5], z1, fmaf(H[2], x3, fmaf(H[3], x2, fmaf(H[4], x1, H[5]*x0))));
            float B5 = fmaf(H[0], x5, fmaf(C2[5], z2, H[1]*x4));
            float y5 = A5 + B5;
            float A6 = fmaf(C1[6], z1, fmaf(H[3], x3, fmaf(H[4], x2, fmaf(H[5], x1, H[6]*x0))));
            float B6 = fmaf(H[0], x6, fmaf(H[1], x5, fmaf(C2[6], z2, H[2]*x4)));
            float y6 = A6 + B6;
            float A7 = fmaf(C1[7], z1, fmaf(H[4], x3, fmaf(H[5], x2, fmaf(H[6], x1, H[7]*x0))));
            float B7 = fmaf(H[0], x7, fmaf(H[1], x6, fmaf(H[2], x5, fmaf(C2[7], z2, H[3]*x4))));
            float y7 = A7 + B7;
            out[i+0]=y0; out[i+1]=y1; out[i+2]=y2; out[i+3]=y3;
            out[i+4]=y4; out[i+5]=y5; out[i+6]=y6; out[i+7]=y7;
            z1 = fmaf(-a1, y7, fmaf(-a2, y6, fmaf(b1, x7, b2*x6)));
            z2 = fmaf(-a2, y7, b2*x7);
        }
    }
    for (; i < n; i++) {
        float x = in[i];
        float y = fmaf(b0, x, z1);
        z1 = fmaf(-a1, y, fmaf(b1, x, z2));
        z2 = fmaf(b2, x, -a2 * y);
        out[i] = y;
    }
    q->z1 = z1; q->z2 = z2;
}

void run_filter(int mode, const double *secs, int nsec, const float *in, float *out, size_t n) {
    memcpy(out, in, n * sizeof(float));
    if (mode == 0) { // vDSP_biquad
        vDSP_biquad_Setup s = vDSP_biquad_CreateSetup(secs, (vDSP_Length)nsec);
        float delay[16] = {0};
        vDSP_biquad(s, delay, in, 1, out, 1, (vDSP_Length)n);
        vDSP_biquad_DestroySetup(s);
    } else if (mode == 1) { // vDSP_biquadD
        vDSP_biquad_SetupD s = vDSP_biquad_CreateSetupD(secs, (vDSP_Length)nsec);
        double *di = (double*)malloc(n*sizeof(double));
        double *do_ = (double*)malloc(n*sizeof(double));
        for (size_t i=0;i<n;i++) di[i] = (double)in[i];
        double delay[16] = {0};
        vDSP_biquadD(s, delay, di, 1, do_, 1, (vDSP_Length)n);
        for (size_t i=0;i<n;i++) out[i] = (float)do_[i];
        free(di); free(do_);
        vDSP_biquad_DestroySetupD(s);
    } else if (mode == 2) { // 3-tier LsmBiquad
        for (int s = 0; s < nsec; s++) {
            LsmBq q;
            lsm_init(&q, (float)secs[s*5+0], (float)secs[s*5+1], (float)secs[s*5+2], (float)secs[s*5+3], (float)secs[s*5+4]);
            lsm_proc(&q, out, out, n);
        }
    } else if (mode == 3) { // scalar TDF-II f32 FMA
        for (int s = 0; s < nsec; s++) {
            float b0=secs[s*5+0], b1=secs[s*5+1], b2=secs[s*5+2], a1=secs[s*5+3], a2=secs[s*5+4];
            float z1=0, z2=0;
            for (size_t i=0;i<n;i++) {
                float x=out[i];
                float y=fmaf(b0,x,z1);
                z1=fmaf(-a1,y,fmaf(b1,x,z2));
                z2=fmaf(b2,x,-a2*y);
                out[i]=y;
            }
        }
    } else if (mode == 4) { // DF-I f32 FMA
        for (int s = 0; s < nsec; s++) {
            float b0=secs[s*5+0], b1=secs[s*5+1], b2=secs[s*5+2], a1=secs[s*5+3], a2=secs[s*5+4];
            float x1=0, x2=0, y1=0, y2=0;
            for (size_t i=0;i<n;i++) {
                float x=out[i];
                float y=fmaf(b0,x,fmaf(b1,x1,fmaf(b2,x2,fmaf(-a1,y1,-a2*y2))));
                x2=x1; x1=x; y2=y1; y1=y;
                out[i]=y;
            }
        }
    } else if (mode == 5) { // DF-II f32 FMA
        for (int s = 0; s < nsec; s++) {
            float b0=secs[s*5+0], b1=secs[s*5+1], b2=secs[s*5+2], a1=secs[s*5+3], a2=secs[s*5+4];
            float w1=0, w2=0;
            for (size_t i=0;i<n;i++) {
                float x=out[i];
                float w=fmaf(-a1,w1,fmaf(-a2,w2,x));
                float y=fmaf(b0,w,fmaf(b1,w1,b2*w2));
                w2=w1; w1=w;
                out[i]=y;
            }
        }
    } else if (mode == 6) { // TDF-II f64 state, f32 coeffs
        for (int s = 0; s < nsec; s++) {
            double b0=(float)secs[s*5+0], b1=(float)secs[s*5+1], b2=(float)secs[s*5+2], a1=(float)secs[s*5+3], a2=(float)secs[s*5+4];
            double z1=0, z2=0;
            for (size_t i=0;i<n;i++) {
                double x=(double)out[i];
                double y=b0*x+z1;
                z1=b1*x-a1*y+z2;
                z2=b2*x-a2*y;
                out[i]=(float)y;
            }
        }
    }
}
"""
c_path = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step94_bq.c"
so_path = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step94_bq.dylib"
with open(c_path, "w") as f: f.write(c_code)
subprocess.check_call(["clang", "-O2", "-shared", "-fPIC", "-framework", "Accelerate", "-lm", c_path, "-o", so_path])

lib = ctypes.CDLL(so_path)
lib.run_filter.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
acc.vDSP_vpoly.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t, ctypes.c_size_t]
libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libm.expf.argtypes = [ctypes.c_float]; libm.expf.restype = ctypes.c_float

S_safe = f32(1.0 + f32(1e-6))
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs_v = array.array("f", [-c3, 0.0, c1, 0.0])
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

secs = []
for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
    K = math.tan(math.pi * fc / 48000.0); K2 = K*K
    for s in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
        d = 1.0 + c*K + K2
        b0 = (K2 if is_lp else 1.0)/d; b1 = (2.0 if is_lp else -2.0)*b0
        secs.extend([b0, b1, b0, 2.0*(K2-1.0)/d, (1.0-c*K+K2)/d])

# Collect 12 points from step93
N_ss = 30720; kf = 107
r512 = float(libm.expf(ctypes.c_float(f32(-512.0/4800.0))))
sin5 = [math.sin(2*math.pi*5*i/512.0) for i in range(512)]
sin107 = [math.sin(2*math.pi*kf*i/512.0) for i in range(512)]

cases = []
for j in range(12):
    m_tgt = 1.28 + j * 0.0025
    rat_tgt = m_tgt * (2.0**-6)
    A_f = 0.5 * rat_tgt / 0.898
    blk1 = [f32(0.5 * sin5[i] + A_f * sin107[i]) for i in range(512)]
    L_s = array.array("f", blk1 * 60)
    sig = oracle.interleave([L_s, L_s])
    r_o = oracle.run_box("ControlFreakLF", sig, 2, block_size=512, overrides=ov_sat)
    st = N_ss - 512; sub_in = sig[st*2:]; sub_r = r_o[st*2:]
    # get rough u_ref
    ya0 = array.array("f", [0.0]*N_ss)
    lib.run_filter(1, (ctypes.c_double*15)(*secs), 3, as_f32_ptr(L_s), as_f32_ptr(ya0), N_ss)
    D = 0.0
    for blk in range(60):
        s_i = blk*512
        rf = math.sqrt(sum(L_s[i]*L_s[i] for i in range(s_i, s_i+512))/512.0)
        rb = math.sqrt(sum(ya0[i]*ya0[i] for i in range(s_i, s_i+512))/512.0)
        D = r512*D + (1-r512)*(20.0*math.log10(rb/(rf+1e-6)+1e-6))
    u0 = f2u(f32(pow(10.0, 0.5*(D+30.0)/20.0)*float(S_safe)))
    u_ref = u0
    for ds in range(-16, 17):
        sv = u2f(u0+ds); isv = f32(1.0/sv)
        u = array.array("f", [max(-cl, min(cl, f32(x*sv))) for x in sub_in])
        w = array.array("f", [0.0]*1024)
        acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, 1024, 3)
        p = array.array("f", [f32(w[i]*isv) for i in range(1024)])
        if oracle.compare_f32(sub_r, p)["diffs"] == 0:
            u_ref = u0 + ds; break
    cases.append((j, L_s, u_ref))

orders = [
    ("s0-s1-lp", secs),
    ("s1-s0-lp", secs[5:10] + secs[0:5] + secs[10:15]),
    ("lp-s0-s1", secs[10:15] + secs[0:10]),
    ("lp-s1-s0", secs[10:15] + secs[5:10] + secs[0:5]),
]
modes = [(0, "vDSP_bq"), (1, "vDSP_bqD"), (2, "3tier_LSM"), (3, "TDF2_f32"), (4, "DFI_f32"), (5, "DFII_f32"), (6, "TDF2_f64s")]

for m_id, m_name in modes:
    for o_name, s_list in orders:
        if m_id == 1 and o_name != "s0-s1-lp": continue
        c_s = (ctypes.c_double*15)(*s_list)
        errs = []
        for j, L_s, u_ref in cases:
            ya = array.array("f", [0.0]*N_ss)
            lib.run_filter(m_id, c_s, 3, as_f32_ptr(L_s), as_f32_ptr(ya), N_ss)
            D = 0.0
            for blk in range(60):
                s_i = blk*512
                rf = math.sqrt(sum(L_s[i]*L_s[i] for i in range(s_i, s_i+512))/512.0)
                rb = math.sqrt(sum(ya[i]*ya[i] for i in range(s_i, s_i+512))/512.0)
                D = r512*D + (1-r512)*(20.0*math.log10(rb/(rf+1e-6)+1e-6))
            u_p = f2u(f32(pow(10.0, 0.5*(D+30.0)/20.0)*float(S_safe)))
            errs.append(u_p - u_ref)
        mx = max(abs(e) for e in errs)
        tot = sum(abs(e) for e in errs)
        print(f"{m_name:9s} {o_name:8s}: tot={tot:3d} max={mx:2d} | {errs}")
