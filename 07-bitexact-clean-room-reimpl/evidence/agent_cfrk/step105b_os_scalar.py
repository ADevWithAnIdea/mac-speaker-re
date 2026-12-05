"""Step 105b: Test scalar FIR realizations (DF/Transposed, FMA/no-FMA, f32/f64) for OS1."""
import array, ctypes, math, struct, subprocess, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32

c_code = r"""
#include <math.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF

static void run_fir(int mode, const float *h, int ntaps, const float *in, float *out, size_t n) {
    float buf[64] = {0};
    double bufd[64] = {0};
    for (size_t i = 0; i < n; i++) {
        float x = in[i];
        if (mode == 0) {
            memmove(buf + 1, buf, (ntaps - 1)*sizeof(float)); buf[0] = x;
            float acc = 0.0f;
            for (int k = 0; k < ntaps; k++) acc = acc + h[k] * buf[k];
            out[i] = acc;
        } else if (mode == 1) {
            memmove(buf + 1, buf, (ntaps - 1)*sizeof(float)); buf[0] = x;
            float acc = 0.0f;
            for (int k = 0; k < ntaps; k++) acc = fmaf(h[k], buf[k], acc);
            out[i] = acc;
        } else if (mode == 2) {
            memmove(buf + 1, buf, (ntaps - 1)*sizeof(float)); buf[0] = x;
            float acc = 0.0f;
            for (int k = ntaps - 1; k >= 0; k--) acc = acc + h[k] * buf[k];
            out[i] = acc;
        } else if (mode == 3) {
            memmove(buf + 1, buf, (ntaps - 1)*sizeof(float)); buf[0] = x;
            float acc = 0.0f;
            for (int k = ntaps - 1; k >= 0; k--) acc = fmaf(h[k], buf[k], acc);
            out[i] = acc;
        } else if (mode == 4) {
            float y = h[0] * x + buf[0];
            for (int k = 0; k < ntaps - 2; k++) buf[k] = h[k + 1] * x + buf[k + 1];
            buf[ntaps - 2] = h[ntaps - 1] * x;
            out[i] = y;
        } else if (mode == 5) {
            float y = fmaf(h[0], x, buf[0]);
            for (int k = 0; k < ntaps - 2; k++) buf[k] = fmaf(h[k + 1], x, buf[k + 1]);
            buf[ntaps - 2] = h[ntaps - 1] * x;
            out[i] = y;
        } else if (mode == 6) {
            memmove(buf + 1, buf, (ntaps - 1)*sizeof(float)); buf[0] = x;
            double acc = 0.0;
            for (int k = 0; k < ntaps; k++) acc += (double)h[k] * (double)buf[k];
            out[i] = (float)acc;
        } else if (mode == 7) {
            double xd = (double)x;
            double y = (double)h[0] * xd + bufd[0];
            for (int k = 0; k < ntaps - 2; k++) bufd[k] = (double)h[k + 1] * xd + bufd[k + 1];
            bufd[ntaps - 2] = (double)h[ntaps - 1] * xd;
            out[i] = (float)y;
        }
    }
}

void test_os1_scalar(int mode, const float *u25, const float *in, float *out, size_t n, float sf, float inv_sf) {
    float h49[49];
    for (int i = 0; i < 49; i++) h49[i] = u25[abs(i - 24)];
    float *up_in = (float*)malloc(2*n*sizeof(float));
    float *up_out = (float*)malloc(2*n*sizeof(float));
    float *dn_out = (float*)malloc(2*n*sizeof(float));
    for (size_t i = 0; i < n; i++) { up_in[2*i] = 2.0f * (in[i] * sf); up_in[2*i+1] = 0.0f; }
    run_fir(mode, h49, 49, up_in, up_out, 2*n);
    run_fir(mode, h49, 49, up_out, dn_out, 2*n);
    for (size_t i = 0; i < n; i++) out[i] = (i < 24) ? 0.0f : (dn_out[2*i] * inv_sf);
    free(up_in); free(up_out); free(dn_out);
}
"""
cp = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step105b_os.c"
sp = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step105b_os.dylib"
with open(cp, "w") as f: f.write(c_code)
subprocess.check_call(["clang", "-O2", "-shared", "-fPIC", "-lm", cp, "-o", sp])
lib = ctypes.CDLL(sp)
lib.test_os1_scalar.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_float, ctypes.c_float]

OS1_HALF = array.array("f", [
     0.374997892,  0.291651887,  0.108866543, -0.037677728, -0.069645427,
    -0.019767308,  0.027728625,  0.027784864, -0.000000194, -0.016353281,
    -0.009512241,  0.003869603,  0.007495039,  0.002090568, -0.002760333,
    -0.002519616, -0.000000064,  0.001131516,  0.000551591, -0.000182269,
    -0.000275679, -0.000057161,  0.000052375,  0.000029731,  0.000000005,
])
sf = struct.unpack("<f", struct.pack("<I", 0x3f800008))[0]; inv_sf = f32(1.0 / sf)
ov_os0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1),
          ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0), ("ControlFreakHF", 17, 20.0)]
sig05 = array.array("f", [0.0]*512); sig05[100] = 0.5
ref05 = oracle.run_box("ControlFreakHF", oracle.interleave([sig05, sig05]), 2, block_size=512, overrides=ov_os0)
ref05L = array.array("f", [ref05[i*2] for i in range(512)])

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
hf_L = array.array("f", chs[2][:32768])
ref_real = oracle.run_box("ControlFreakHF", oracle.interleave([hf_L, array.array("f", chs[3][:32768])]), 2, block_size=512, overrides=ov_os0)
ref_realL = array.array("f", [ref_real[i*2] for i in range(32768)])

print(f"ORACLE impulse: m=-1:{ref05L[123]/0.5:+.10f} m=0:{ref05L[124]/0.5:+.10f} m=+1:{ref05L[125]/0.5:+.10f}")
for m, mn in [(0,"DF_nofma_0..48"), (1,"DF_fma_0..48"), (2,"DF_nofma_48..0"), (3,"DF_fma_48..0"), (4,"Trans_nofma"), (5,"Trans_fma"), (6,"DF_f64acc"), (7,"Trans_f64s")]:
    o1 = array.array("f", [0.0]*512)
    lib.test_os1_scalar(m, as_f32_ptr(OS1_HALF), as_f32_ptr(sig05), as_f32_ptr(o1), 512, sf, inv_sf)
    o2 = array.array("f", [0.0]*32768)
    lib.test_os1_scalar(m, as_f32_ptr(OS1_HALF), as_f32_ptr(hf_L), as_f32_ptr(o2), 32768, sf, inv_sf)
    c1 = oracle.compare_f32(ref05L, o1); c2 = oracle.compare_f32(ref_realL, o2)
    print(f"  {mn:15s}: m=-1:{o1[123]/0.5:+.10f} m=0:{o1[124]/0.5:+.10f} m=+1:{o1[125]/0.5:+.10f} | imp={c1['snr_db']:.2f} dB | real={c2['snr_db']:.2f} dB (max={c2['max_abs']:.2e})")
