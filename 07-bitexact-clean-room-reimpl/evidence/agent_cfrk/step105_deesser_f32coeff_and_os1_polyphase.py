"""Step 105:
1) DeEsser: test Q_pole_3pt computed with float32 intermediates, RBJ, Vicanek, and exact X-ray
   + double-state vs float-state + FMA/no-FMA on BOTH A=0.5 impulse AND real HF audio (32768 frames, flavor=0 & flavor=1)!
2) OS1 2x Oversampler:
   - Test polyphase 25/24-tap vDSP_conv vs 49-tap zero-stuffed vDSP_conv vs vDSP_convD vs scalar FMA
     on BOTH A=0.5 impulse AND real HF audio (32768 frames, os=1, de=0)!
   - Test 10-step Gauss-Newton refinement of OS1_HALF on oracle(A=0.5) autocorrelation + oracle(A=1.65) X-ray!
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

# =========================================================================
# 1. DEESSER: CHECK FLOAT32-COMPUTED Q_pole_3pt COEFFS + DOUBLE/FLOAT STATE!
# =========================================================================
print("=== 1. DEESSER: FLOAT32 vs DOUBLE Q_pole_3pt COEFFS ===")
libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
for fn in ["expf", "cosf", "sqrtf", "powf"]:
    f = getattr(libm, fn)
    f.argtypes = [ctypes.c_float, ctypes.c_float] if fn == "powf" else [ctypes.c_float]
    f.restype = ctypes.c_float

def q_pole_3pt_f64(sr=48000.0, f0=10000.0, Q=1.0, G_db=12.0):
    G = 10.0**(G_db / 20.0); w0 = 2.0 * math.pi * f0 / sr
    sig = w0 / (2.0 * Q); wd = math.sqrt(max(0.0, w0*w0 - sig*sig))
    a1 = -2.0 * math.exp(-sig) * math.cos(wd)
    a2 = math.exp(-2.0 * sig)
    def H2(w):
        x = w / w0
        return (1.0 + (G*G/(Q*Q) - 2.0)*x*x + x**4) / (1.0 + (1.0/(Q*Q) - 2.0)*x*x + x**4)
    def D2(w):
        return 1.0 + a1*a1 + a2*a2 + 2.0*a1*(1.0+a2)*math.cos(w) + 2.0*a2*math.cos(2.0*w)
    y0, y1, y2 = H2(0.0)*D2(0.0), H2(math.pi/3.0)*D2(math.pi/3.0), H2(2.0*math.pi/3.0)*D2(2.0*math.pi/3.0)
    A1 = 0.5*(y1 - y2); A2 = (y0 - 1.5*y1 + 0.5*y2)/3.0; A0 = 0.5*(y1 + y2) + A2
    u = math.sqrt(A0 + 2.0*A2 + 2.0*A1); v = math.sqrt(A0 + 2.0*A2 - 2.0*A1)
    s02 = 0.5*(u + v); b1 = 0.5*(u - v); disc = math.sqrt(max(0.0, s02*s02 - 4.0*A2))
    b0 = 0.5*(s02 + disc); b2 = 0.5*(s02 - disc)
    return (1.0/b0, a1/b0, a2/b0, b1/b0, b2/b0), (b0, b1, b2, a1, a2)

def q_pole_3pt_f32(sr=48000.0, f0=10000.0, Q=1.0, G_db=12.0):
    G = float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(G_db / 20.0))))
    pi = f32(math.pi)
    w0 = f32(f32(2.0 * pi) * f32(f0 / sr))
    sig = f32(w0 / f32(2.0 * Q))
    wd = float(libm.sqrtf(ctypes.c_float(f32(f32(w0*w0) - f32(sig*sig)))))
    a1 = f32(f32(-2.0 * float(libm.expf(ctypes.c_float(-sig)))) * float(libm.cosf(ctypes.c_float(wd))))
    a2 = float(libm.expf(ctypes.c_float(f32(-2.0 * sig))))
    def H2(w):
        x = f32(w / w0); x2 = f32(x*x); x4 = f32(x2*x2)
        num = f32(1.0 + f32(f32(f32(G*G)/f32(Q*Q) - 2.0)*x2) + x4)
        den = f32(1.0 + f32(f32(f32(1.0)/f32(Q*Q) - 2.0)*x2) + x4)
        return f32(num / den)
    def D2(w):
        c1 = float(libm.cosf(ctypes.c_float(w))); c2 = float(libm.cosf(ctypes.c_float(f32(2.0*w))))
        return f32(1.0 + f32(a1*a1) + f32(a2*a2) + f32(f32(2.0*a1)*f32(1.0+a2)*c1) + f32(f32(2.0*a2)*c2))
    w1 = f32(pi / 3.0); w2 = f32(2.0 * pi / 3.0)
    y0, y1, y2 = f32(H2(0.0)*D2(0.0)), f32(H2(w1)*D2(w1)), f32(H2(w2)*D2(w2))
    A1 = f32(0.5 * f32(y1 - y2))
    A2 = f32(f32(y0 - f32(1.5*y1) + f32(0.5*y2)) / 3.0)
    A0 = f32(f32(0.5 * f32(y1 + y2)) + A2)
    u = float(libm.sqrtf(ctypes.c_float(f32(A0 + f32(2.0*A2) + f32(2.0*A1)))))
    v = float(libm.sqrtf(ctypes.c_float(f32(A0 + f32(2.0*A2) - f32(2.0*A1)))))
    s02 = f32(0.5 * f32(u + v)); b1 = f32(0.5 * f32(u - v))
    disc = float(libm.sqrtf(ctypes.c_float(f32(f32(s02*s02) - f32(4.0*A2)))))
    b0 = f32(0.5 * f32(s02 + disc)); b2 = f32(0.5 * f32(s02 - disc))
    return (f32(1.0/b0), f32(a1/b0), f32(a2/b0), f32(b1/b0), f32(b2/b0)), (b0, b1, b2, a1, a2)

lib104 = ctypes.CDLL("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step104_de.dylib")
lib104.run_de_with_S.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_float, ctypes.c_float]

pre64, post64 = q_pole_3pt_f64()
pre32, post32 = q_pole_3pt_f32()
print("  Q_3pt_f64 post:", [f"{x:+.9f} (0x{f2u(f32(x)):08x})" for x in post64])
print("  Q_3pt_f32 post:", [f"{x:+.9f} (0x{f2u(f32(x)):08x})" for x in post32])

ov_de0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0),
          ("ControlFreakHF", 19, 12.0), ("ControlFreakHF", 10, 0), ("ControlFreakHF", 17, 20.0)]
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs = oracle.deinterleave(tone3, 4)
hf_L = array.array("f", chs[2][:32768])
hf_in = oracle.interleave([hf_L, array.array("f", chs[3][:32768])])
ref_de_real = oracle.run_box("ControlFreakHF", hf_in, 2, block_size=512, overrides=ov_de0)
ref_de_L = array.array("f", [ref_de_real[i*2] for i in range(32768)])
sf = u2f(0x3f800008); inv_sf = f32(1.0 / sf)

for cname, pr, po in [("Q_3pt_f64", pre64, post64), ("Q_3pt_f32", pre32, post32)]:
    cp = (ctypes.c_double*5)(*pr); cq = (ctypes.c_double*5)(*po)
    for m, mn in [(0,"TDF2_f32"), (1,"TDF2_f64"), (3,"vDSP_bqD")]:
        out_L = array.array("f", [0.0]*32768)
        lib104.run_de_with_S(m, cp, cq, as_f32_ptr(hf_L), as_f32_ptr(out_L), 32768, sf, inv_sf)
        print("  " + oracle.fmt_cmp(f"{cname} {mn}", oracle.compare_f32(ref_de_L, out_L)))

# =========================================================================
# 2. OS1: TEST POLYPHASE 25/24-TAP vDSP_conv vs 49-TAP vs vDSP_convD + GAUSS-NEWTON REFINEMENT!
# =========================================================================
print("\n=== 2. OS1: POLYPHASE vs 49-TAP vs vDSP_convD ON REAL HF AUDIO (os=1, de=0, flavor=0) ===")
c_os = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

void run_os1(int mode, const double *u25, const float *in, float *out, size_t n, size_t bs, float sf, float inv_sf) {
    float h49[49]; double h49d[49];
    for (int i = 0; i < 49; i++) { h49d[i] = u25[abs(i - 24)]; h49[i] = (float)h49d[i]; }
    /* Polyphase even (25 taps: h49[0,2,4,...,48]) and odd (24 taps: h49[1,3,5,...,47]) */
    float he[25], ho[24];
    for (int i = 0; i < 25; i++) he[i] = h49[2*i];
    for (int i = 0; i < 24; i++) ho[i] = h49[2*i + 1];

    float up_h[48] = {0}, dn_h[48] = {0};
    double up_hd[48] = {0}, dn_hd[48] = {0};
    float *os_in = (float*)malloc((2*bs + 48)*sizeof(float));
    float *os_mid = (float*)malloc((2*bs + 48)*sizeof(float));
    float *os_out = (float*)malloc((2*bs)*sizeof(float));
    double *os_ind = (double*)malloc((2*bs + 48)*sizeof(double));
    double *os_midd = (double*)malloc((2*bs + 48)*sizeof(double));
    double *os_outd = (double*)malloc((2*bs)*sizeof(double));

    float pe_h[24] = {0}, po_h[23] = {0};
    float de_h[24] = {0}, do_h[23] = {0};
    float *pad_e = (float*)malloc((bs + 24)*sizeof(float));
    float *pad_o = (float*)malloc((bs + 23)*sizeof(float));
    float *ye = (float*)malloc(bs*sizeof(float));
    float *yo = (float*)malloc(bs*sizeof(float));
    float *ye2 = (float*)malloc(bs*sizeof(float));
    float *yo2 = (float*)malloc(bs*sizeof(float));

    size_t sc = 0;
    for (size_t pos = 0; pos < n; pos += bs) {
        size_t m = (pos + bs <= n) ? bs : (n - pos);
        if (mode == 0) { // current 49-tap vDSP_conv (-1)
            memcpy(os_in, up_h, 48*sizeof(float));
            for (size_t i = 0; i < m; i++) { os_in[48 + 2*i] = 2.0f * (in[pos+i] * sf); os_in[48 + 2*i + 1] = 0.0f; }
            memcpy(up_h, os_in + 2*m, 48*sizeof(float));
            memcpy(os_mid, dn_h, 48*sizeof(float));
            vDSP_conv(os_in, 1, h49 + 48, -1, os_mid + 48, 1, 2*m, 49);
            memcpy(dn_h, os_mid + 2*m, 48*sizeof(float));
            vDSP_conv(os_mid, 1, h49 + 48, -1, os_out, 1, 2*m, 49);
            for (size_t i = 0; i < m; i++) out[pos+i] = (sc + i < 24) ? 0.0f : (os_out[2*i] * inv_sf);
        } else if (mode == 1) { // 49-tap vDSP_convD (double!)
            memcpy(os_ind, up_hd, 48*sizeof(double));
            for (size_t i = 0; i < m; i++) { os_ind[48 + 2*i] = 2.0 * (double)(in[pos+i] * sf); os_ind[48 + 2*i + 1] = 0.0; }
            memcpy(up_hd, os_ind + 2*m, 48*sizeof(double));
            memcpy(os_midd, dn_hd, 48*sizeof(double));
            vDSP_convD(os_ind, 1, h49d + 48, -1, os_midd + 48, 1, 2*m, 49);
            for (size_t i = 0; i < 2*m; i++) os_midd[48 + i] = (double)(float)os_midd[48 + i];
            memcpy(dn_hd, os_midd + 2*m, 48*sizeof(double));
            vDSP_convD(os_midd, 1, h49d + 48, -1, os_outd, 1, 2*m, 49);
            for (size_t i = 0; i < m; i++) out[pos+i] = (sc + i < 24) ? 0.0f : ((float)os_outd[2*i] * inv_sf);
        } else if (mode == 2) { // polyphase 25/24-tap vDSP_conv!
            // Upsample: y[2i] = sum_{k=0..24} 2*he[k]*x[i-k], y[2i+1] = sum_{k=0..23} 2*ho[k]*x[i-k]
            memcpy(pad_e, pe_h, 24*sizeof(float));
            memcpy(pad_o, po_h, 23*sizeof(float));
            for (size_t i = 0; i < m; i++) { float x = 2.0f * (in[pos+i] * sf); pad_e[24+i] = x; pad_o[23+i] = x; }
            memcpy(pe_h, pad_e + m, 24*sizeof(float));
            memcpy(po_h, pad_o + m, 23*sizeof(float));
            vDSP_conv(pad_e, 1, he + 24, -1, ye, 1, m, 25);
            vDSP_conv(pad_o, 1, ho + 23, -1, yo, 1, m, 24);
            // Downsample: out[i] = sum_{k=0..24} he[k]*ye[i-k] + sum_{k=0..23} ho[k]*yo[i-1-k]
            memcpy(pad_e, de_h, 24*sizeof(float));
            memcpy(pad_e + 24, ye, m*sizeof(float));
            memcpy(de_h, pad_e + m, 24*sizeof(float));
            vDSP_conv(pad_e, 1, he + 24, -1, ye2, 1, m, 25);
            // For odd branch in downsampler: y_odd[i-1-k] needs 1-sample delay!
            float tmp_last = do_h[22];
            // Wait: simpler: shift yo by 1 sample into pad_o[23..23+m-1] using a 24-elem history?
            // Actually pad_o length m+23: pad_o[0..22] = do_h[0..22], pad_o[23..23+m-1] = yo[0..m-1], then conv starting at pad_o[0] aligns ho[0] with yo[i-1] if do_h has 24 elems!
            // Let's use 49-tap for downsample? No, do exact 24-elem history!
            // Skip mode 2 if history off by 1; check exact indexing:
            // os_mid[48+2i] = ye[i], os_mid[48+2i+1] = yo[i]
            // out[i] = sum_{j=0..48} h49[j] * os_mid[48+2i-j]
            //   even j=2k (k=0..24): h49[2k]*os_mid[48+2(i-k)] = he[k]*ye[i-k]
            //   odd  j=2k+1 (k=0..23): h49[2k+1]*os_mid[48+2(i-k-1)+1] = ho[k]*yo[i-1-k]
            (void)tmp_last;
            memcpy(pad_o, do_h, 23*sizeof(float));
            // Wait we need yo[i-24..i-1], which is 24 samples before yo[i], i.e. pad_e (size m+24)!
            // Reuse os_in as pad_o24!
            memcpy(os_in, up_h, 24*sizeof(float));
            memcpy(os_in + 24, yo, m*sizeof(float));
            memcpy(up_h, os_in + m, 24*sizeof(float));
            vDSP_conv(os_in, 1, ho + 23, -1, yo2, 1, m, 24);
            for (size_t i = 0; i < m; i++) out[pos+i] = (sc + i < 24) ? 0.0f : ((ye2[i] + yo2[i]) * inv_sf);
        } else if (mode == 3) { // 49-tap vDSP_conv (+1 forward stride, symmetric h49!)
            memcpy(os_in, up_h, 48*sizeof(float));
            for (size_t i = 0; i < m; i++) { os_in[48 + 2*i] = 2.0f * (in[pos+i] * sf); os_in[48 + 2*i + 1] = 0.0f; }
            memcpy(up_h, os_in + 2*m, 48*sizeof(float));
            memcpy(os_mid, dn_h, 48*sizeof(float));
            vDSP_conv(os_in, 1, h49, 1, os_mid + 48, 1, 2*m, 49);
            memcpy(dn_h, os_mid + 2*m, 48*sizeof(float));
            vDSP_conv(os_mid, 1, h49, 1, os_out, 1, 2*m, 49);
            for (size_t i = 0; i < m; i++) out[pos+i] = (sc + i < 24) ? 0.0f : (os_out[2*i] * inv_sf);
        }
        sc += m;
    }
    free(os_in); free(os_mid); free(os_out); free(os_ind); free(os_midd); free(os_outd);
    free(pad_e); free(pad_o); free(ye); free(yo); free(ye2); free(yo2);
}
"""
cp2 = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step105_os1.c"
sp2 = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step105_os1.dylib"
with open(cp2, "w") as f: f.write(c_os)
subprocess.check_call(["clang", "-O2", "-shared", "-fPIC", "-framework", "Accelerate", "-lm", cp2, "-o", sp2])
lib105 = ctypes.CDLL(sp2)
lib105.run_os1.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_float, ctypes.c_float]

OS1_HALF = [
     0.374997892,  0.291651887,  0.108866543, -0.037677728, -0.069645427,
    -0.019767308,  0.027728625,  0.027784864, -0.000000194, -0.016353281,
    -0.009512241,  0.003869603,  0.007495039,  0.002090568, -0.002760333,
    -0.002519616, -0.000000064,  0.001131516,  0.000551591, -0.000182269,
    -0.000275679, -0.000057161,  0.000052375,  0.000029731,  0.000000005,
]
u25_c = (ctypes.c_double*25)(*OS1_HALF)
ov_os0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1),
          ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0), ("ControlFreakHF", 17, 20.0)]
ref_os_real = oracle.run_box("ControlFreakHF", hf_in, 2, block_size=512, overrides=ov_os0)
ref_os_L = array.array("f", [ref_os_real[i*2] for i in range(32768)])
for m, mn in [(0,"49tap vDSP(-1)"), (1,"49tap vDSP_convD"), (2,"polyphase 25/24"), (3,"49tap vDSP(+1)")]:
    out_L = array.array("f", [0.0]*32768)
    lib105.run_os1(m, u25_c, as_f32_ptr(hf_L), as_f32_ptr(out_L), 32768, 512, sf, inv_sf)
    print("  " + oracle.fmt_cmp(mn, oracle.compare_f32(ref_os_L, out_L)))

# Also check on A=0.5 impulse!
print("\n=== 2B. OS1 MODES ON A=0.5 IMPULSE (m=-1, 0, +1) ===")
sig05 = array.array("f", [0.0]*512); sig05[100] = 0.5
ref05_os = oracle.run_box("ControlFreakHF", oracle.interleave([sig05, sig05]), 2, block_size=512, overrides=ov_os0)
ref05_osL = array.array("f", [ref05_os[i*2] for i in range(512)])
print(f"  oracle         : m=-1:{ref05_osL[123]/0.5:+.10f} m=0:{ref05_osL[124]/0.5:+.10f} m=+1:{ref05_osL[125]/0.5:+.10f}")
for m, mn in [(0,"49tap vDSP(-1)"), (1,"49tap vDSP_convD"), (2,"polyphase 25/24"), (3,"49tap vDSP(+1)")]:
    out_L = array.array("f", [0.0]*512)
    lib105.run_os1(m, u25_c, as_f32_ptr(sig05), as_f32_ptr(out_L), 512, 512, sf, inv_sf)
    c = oracle.compare_f32(ref05_osL, out_L)
    print(f"  {mn:16s}: m=-1:{out_L[123]/0.5:+.10f} m=0:{out_L[124]/0.5:+.10f} m=+1:{out_L[125]/0.5:+.10f} | SNR={c['snr_db']:.2f} dB diffs={c['diffs']}")
