"""p296:
  1. Static curve 1 ULP -> 0 ULP: test float32 spline evaluation, double vs float expf/powf, Horner vs direct,
     and check ALL 13 knots + 41 fine points!
  2. Branch 1 13 ULP -> 0 ULP: test exact BS.1770-4 published 48 kHz f64 vs f32 coeffs, exact bilinear 80 Hz HPF
     (f64 vs f32 prewarp), 10*log10f vs 10*log10, vDSP_vdbcon, and f32 vs f64 p_fast recurrence!
  3. Quiet-onset per-chunk vs per-512 on speech bs=256 & 4c bs=64/128/256!
"""
import array
import ctypes
import math
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
DC_PROBE = 1.0 / 65536.0
SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
SRC_C = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# --- 1. Static curve 13 knots -> 0 ULP ---
print("=== 1. STATIC CURVE 13-KNOT PRECISION SWEEP ===")
knots = (-40, -34, -30, -29, -28, -24, -20, -18, -14, -12, -10, -6, 0)
n512 = 512
x_dc = array.array("f", [DC_PROBE] * (2 * n512))
refs_dc = {L: oracle.run_box("Norm", x_dc, 2, block_size=512, overrides=[("Norm", 28, float(L))]) for L in knots}

# Also test 3 Branch 1 onset signals (80 Hz, 1 kHz, 4 kHz)
n4k = 4096
x_onsets = {}
ref_onsets = {}
for freq in (80.0, 1000.0, 4000.0):
    xf = array.array("f", [0.0] * (2 * n4k))
    for i in range(n4k):
        xf[2 * i] = math.sin(2.0 * math.pi * freq * i / SR)
        xf[2 * i + 1] = DC_PROBE
    x_onsets[freq] = xf
    ref_onsets[freq] = oracle.run_box("Norm", xf, 2, block_size=512)

def test_static(idx, tag, code):
    cpath = SCRATCH / f"tmp_296s_{idx}.c"
    dpath = SCRATCH / f"tmp_296s_{idx}.dylib"
    cpath.write_text(code)
    subprocess.run(["clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm", str(cpath), "-o", str(dpath)], check=True)
    lib = ctypes.CDLL(str(dpath))
    lib.norm_create.restype = ctypes.c_void_p
    lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                ctypes.c_double, ctypes.c_int]
    lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    lib.norm_destroy.argtypes = [ctypes.c_void_p]
    z = 0
    mx = 0
    bad = []
    for L in knots:
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, float(L), 3.0, 0.0, 0.0, 0)
        out = array.array("f", [0.0] * len(x_dc))
        lib.norm_process_interleaved(st, x_dc.buffer_info()[0], out.buffer_info()[0], n512, 512)
        lib.norm_destroy(st)
        r = oracle.compare_f32(refs_dc[L], out)
        if r["diffs"] == 0:
            z += 1
        else:
            bad.append(f"{L}:{r['max_ulp']}")
        mx = max(mx, r["max_ulp"])
    print(f"  {tag:48s} | 0-ULP={z:2d}/13  max_ulp={mx}  diffs=[{', '.join(bad)}]")
    os.remove(cpath)
    os.remove(dpath)

OLD_G1 = "float g_init = expf((float)gdb_init * (float)(M_LN10 / 20.0)) * (float)st->output_gain_lin;"
OLD_G2 = "float u = expf((float)gdb * (float)(M_LN10 / 20.0)) * (float)st->output_gain_lin;"
assert OLD_G1 in SRC_C and OLD_G2 in SRC_C

test_static(0, "baseline: f64 spline + expf((f32)g*(f32)(ln10/20))", SRC_C)
test_static(1, "f64 spline + (float)exp(g * (M_LN10/20.0))",
            SRC_C.replace(OLD_G1, "float g_init = (float)exp(gdb_init * (M_LN10 / 20.0)) * (float)st->output_gain_lin;")
                 .replace(OLD_G2, "float u = (float)exp(gdb * (M_LN10 / 20.0)) * (float)st->output_gain_lin;"))
test_static(2, "f64 spline + powf(10.0f, (float)(g/20.0))",
            SRC_C.replace(OLD_G1, "float g_init = powf(10.0f, (float)(gdb_init / 20.0)) * (float)st->output_gain_lin;")
                 .replace(OLD_G2, "float u = powf(10.0f, (float)(gdb / 20.0)) * (float)st->output_gain_lin;"))
test_static(3, "f64 spline + __exp10f((float)(g/20.0))",
            SRC_C.replace(OLD_G1, "float g_init = __exp10f((float)(gdb_init / 20.0)) * (float)st->output_gain_lin;")
                 .replace(OLD_G2, "float u = __exp10f((float)(gdb / 20.0)) * (float)st->output_gain_lin;"))
test_static(4, "f64 spline + __exp10f((float)g * 0.05f)",
            SRC_C.replace(OLD_G1, "float g_init = __exp10f((float)gdb_init * 0.05f) * (float)st->output_gain_lin;")
                 .replace(OLD_G2, "float u = __exp10f((float)gdb * 0.05f) * (float)st->output_gain_lin;"))
test_static(5, "f64 spline + expf((float)(g * M_LN10 / 20.0))",
            SRC_C.replace(OLD_G1, "float g_init = expf((float)(gdb_init * M_LN10 / 20.0)) * (float)st->output_gain_lin;")
                 .replace(OLD_G2, "float u = expf((float)(gdb * M_LN10 / 20.0)) * (float)st->output_gain_lin;"))
test_static(6, "f64 spline + (float)__exp10(g / 20.0)",
            SRC_C.replace(OLD_G1, "float g_init = (float)__exp10(gdb_init / 20.0) * (float)st->output_gain_lin;")
                 .replace(OLD_G2, "float u = (float)__exp10(gdb / 20.0) * (float)st->output_gain_lin;"))
test_static(7, "f64 spline + exp2f((float)g * (float)(log2(10)/20))",
            SRC_C.replace(OLD_G1, "float g_init = exp2f((float)gdb_init * (float)(3.32192809488736234787 / 20.0)) * (float)st->output_gain_lin;")
                 .replace(OLD_G2, "float u = exp2f((float)gdb * (float)(3.32192809488736234787 / 20.0)) * (float)st->output_gain_lin;"))

# Also test pure float32 cubic B-spline evaluation + __exp10f / expf / powf!
OLD_BSPLINE = """static double eval_bspline_curve(double L, double h, double T, double M, double U, double D) {
    int k0 = (int)floor((L - T) / h);
    double val = 0.0;
    for (int k = k0 - 1; k <= k0 + 2; k++) {
        double Lk = T + (double)k * h;
        val += pwl_gain(Lk, T, M, U, D) * bspline3((L - Lk) / h);
    }
    return val;
}"""
F32_BSPLINE = """static double eval_bspline_curve(double L, double h, double T, double M, double U, double D) {
    float Lf = (float)L, hf = (float)h, Tf = (float)T, Mf = (float)M, Uf = (float)U, Df = (float)D;
    int k0 = (int)floorf((Lf - Tf) / hf);
    float val = 0.0f;
    for (int k = k0 - 1; k <= k0 + 2; k++) {
        float Lk = Tf + (float)k * hf;
        float g;
        float knee_lo = Tf - (Mf + Uf);
        if (Lk <= knee_lo) g = Mf;
        else if (Lk <= Tf) g = -(Mf / (Mf + Uf)) * (Lk - Tf);
        else g = -((fabsf(Tf) - Df) / fabsf(Tf)) * (Lk - Tf);
        float a = fabsf((Lf - Lk) / hf);
        float w = 0.0f;
        if (a < 1.0f) w = (2.0f / 3.0f) - a * a + 0.5f * a * a * a;
        else if (a < 2.0f) { float t = 2.0f - a; w = (t * t * t) / 6.0f; }
        val += g * w;
    }
    return (double)val;
}"""
assert OLD_BSPLINE in SRC_C
test_static(8, "f32 spline + expf((f32)g*(f32)(ln10/20))", SRC_C.replace(OLD_BSPLINE, F32_BSPLINE))
test_static(9, "f32 spline + __exp10f((f32)g * 0.05f)",
            SRC_C.replace(OLD_BSPLINE, F32_BSPLINE)
                 .replace(OLD_G1, "float g_init = __exp10f((float)gdb_init * 0.05f) * (float)st->output_gain_lin;")
                 .replace(OLD_G2, "float u = __exp10f((float)gdb * 0.05f) * (float)st->output_gain_lin;"))
test_static(10, "f32 spline + powf(10.0f, (f32)g / 20.0f)",
            SRC_C.replace(OLD_BSPLINE, F32_BSPLINE)
                 .replace(OLD_G1, "float g_init = powf(10.0f, (float)gdb_init / 20.0f) * (float)st->output_gain_lin;")
                 .replace(OLD_G2, "float u = powf(10.0f, (float)gdb / 20.0f) * (float)st->output_gain_lin;"))

# --- 2. Branch 1 onset precision sweep (80 Hz, 1 kHz, 4 kHz) ---
print("\n=== 2. BRANCH 1 ONSET PRECISION SWEEP (80 Hz / 1 kHz / 4 kHz) ===")
def test_b1(idx, tag, code):
    cpath = SCRATCH / f"tmp_296b_{idx}.c"
    dpath = SCRATCH / f"tmp_296b_{idx}.dylib"
    cpath.write_text(code)
    subprocess.run(["clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm", str(cpath), "-o", str(dpath)], check=True)
    lib = ctypes.CDLL(str(dpath))
    lib.norm_create.restype = ctypes.c_void_p
    lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                ctypes.c_double, ctypes.c_int]
    lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    lib.norm_destroy.argtypes = [ctypes.c_void_p]
    parts = []
    for freq in (80.0, 1000.0, 4000.0):
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
        out = array.array("f", [0.0] * len(x_onsets[freq]))
        lib.norm_process_interleaved(st, x_onsets[freq].buffer_info()[0], out.buffer_info()[0], n4k, 512)
        lib.norm_destroy(st)
        r = oracle.compare_f32(ref_onsets[freq], out)
        parts.append(f"{int(freq)}Hz:{r['snr_db']:6.2f}dB({r['max_ulp']:2d}u)")
    print(f"  {tag:48s} | " + " | ".join(parts))
    os.remove(cpath)
    os.remove(dpath)

OLD_S1 = """    s1[0] = (double)(float)1.53512485958697;
    s1[1] = (double)(float)-2.69169618940638;
    s1[2] = (double)(float)1.19839281085285;
    s1[3] = (double)(float)-1.69065929318241;
    s1[4] = (double)(float)0.73248077421585;"""

# Exact f64 BS.1770 Stage 1 & bilinear 80 Hz HPF (without f32 cast!)
F64_S1 = """    s1[0] = 1.53512485958697;
    s1[1] = -2.69169618940638;
    s1[2] = 1.19839281085285;
    s1[3] = -1.69065929318241;
    s1[4] = 0.73248077421585;"""

# Exact ITU-R BS.1770-4 analytical bilinear formula for Stage 1 (db=3.999843853973347, f0=1681.974450955533, Q=0.7071752369554196)
ANALYTIC_S1 = """    {
        double db = 3.999843853973347, f0 = 1681.974450955533, Q = 0.7071752369554196;
        double K = tan(M_PI * f0 / st->sr);
        double Vh = pow(10.0, db / 20.0);
        double Vb = pow(Vh, 0.4996667741545416);
        double a0 = 1.0 + K / Q + K * K;
        s1[0] = (Vh + Vb * K / Q + K * K) / a0;
        s1[1] = 2.0 * (K * K - Vh) / a0;
        s1[2] = (Vh - Vb * K / Q + K * K) / a0;
        s1[3] = 2.0 * (K * K - 1.0) / a0;
        s1[4] = (1.0 - K / Q + K * K) / a0;
    }"""

# Classic RBJ Audio EQ Cookbook high-shelf (G=+4.0 dB, f0=1681.97445 Hz, Q=0.70710678)
RBJ_S1 = """    {
        double A = pow(10.0, 4.0 / 40.0);
        double w0 = 2.0 * M_PI * 1681.974450955533 / st->sr;
        double cw = cos(w0), sw = sin(w0);
        double alpha = sw / sqrt(2.0);
        double sqA = sqrt(A);
        double a0 = (A + 1.0) - (A - 1.0) * cw + 2.0 * sqA * alpha;
        s1[0] = (A * ((A + 1.0) + (A - 1.0) * cw + 2.0 * sqA * alpha)) / a0;
        s1[1] = (-2.0 * A * ((A - 1.0) + (A + 1.0) * cw)) / a0;
        s1[2] = (A * ((A + 1.0) + (A - 1.0) * cw - 2.0 * sqA * alpha)) / a0;
        s1[3] = (2.0 * ((A - 1.0) - (A + 1.0) * cw)) / a0;
        s1[4] = ((A + 1.0) - (A - 1.0) * cw - 2.0 * sqA * alpha) / a0;
    }"""

OLD_S2 = """        s2[0] = (double)(float)norm;
        s2[1] = (double)(float)(-2.0 * norm);
        s2[2] = (double)(float)norm;
        s2[3] = (double)(float)(2.0 * (k * k - 1.0) * norm);
        s2[4] = (double)(float)((1.0 - sqrt(2.0) * k + k * k) * norm);"""
F64_S2 = """        s2[0] = norm;
        s2[1] = -2.0 * norm;
        s2[2] = norm;
        s2[3] = 2.0 * (k * k - 1.0) * norm;
        s2[4] = (1.0 - sqrt(2.0) * k + k * k) * norm;"""

OLD_LOG = "double Lf1 = 10.0 * log10(pf > 1e-12 ? pf : 1e-12) - 1.0;"
F32_LOG = "double Lf1 = (double)(10.0f * log10f(pf_hop_max > 1e-12f ? pf_hop_max : 1e-12f) - 1.0f);"

test_b1(0, "baseline (f32 s1 + f32 s2 + f64 log10)", SRC_C)
test_b1(1, "f64 s1 + f64 s2", SRC_C.replace(OLD_S1, F64_S1).replace(OLD_S2, F64_S2))
test_b1(2, "analytic BS.1770-4 s1 + f64 s2", SRC_C.replace(OLD_S1, ANALYTIC_S1).replace(OLD_S2, F64_S2))
test_b1(3, "RBJ +4dB s1 + f64 s2", SRC_C.replace(OLD_S1, RBJ_S1).replace(OLD_S2, F64_S2))
test_b1(4, "f32 s1 + f32 s2 + f32 log10f", SRC_C.replace(OLD_LOG, F32_LOG))
test_b1(5, "f64 p_fast biquad coeffs (no f32 cast)",
        SRC_C.replace("float a_pf_f = (float)exp(-1.0 / (st->sr * 0.030));\n    float b_pf_f = 1.0f - a_pf_f;\n    double pfc[5] = { (double)b_pf_f, 0.0, 0.0, -(double)a_pf_f, 0.0 };",
                      "double a_pf_d = exp(-1.0 / (st->sr * 0.030));\n    double b_pf_d = 1.0 - a_pf_d;\n    float b_pf_f = (float)b_pf_d;\n    double pfc[5] = { b_pf_d, 0.0, 0.0, -a_pf_d, 0.0 };"))
# Test exact ITU-R BS.1770-4 Stage 1 with 15-digit published values vs 6-digit!
# Also test: what if p_fast uses 1st-order Butterworth bilinear at fc = 1/(2*pi*0.030) = 5.30516 Hz?!
test_b1(6, "p_fast bilinear 1-pole at 5.30516 Hz",
        SRC_C.replace("float a_pf_f = (float)exp(-1.0 / (st->sr * 0.030));\n    float b_pf_f = 1.0f - a_pf_f;\n    double pfc[5] = { (double)b_pf_f, 0.0, 0.0, -(double)a_pf_f, 0.0 };",
                      "double kpf = tan(M_PI / (st->sr * 2.0 * M_PI * 0.030));\n    float b_pf_f = (float)(kpf / (1.0 + kpf));\n    float a1_pf = (float)((kpf - 1.0) / (1.0 + kpf));\n    double pfc[5] = { b_pf_f, b_pf_f, 0.0, a1_pf, 0.0 };"))
# Test vDSP_biquad (not biquadm) / 3-tier NormBiquad for sc & pf!
test_b1(7, "s1+s2 f64 + p_fast f64 + f32 log10f",
        SRC_C.replace(OLD_S1, F64_S1).replace(OLD_S2, F64_S2).replace(OLD_LOG, F32_LOG)
             .replace("float a_pf_f = (float)exp(-1.0 / (st->sr * 0.030));\n    float b_pf_f = 1.0f - a_pf_f;\n    double pfc[5] = { (double)b_pf_f, 0.0, 0.0, -(double)a_pf_f, 0.0 };",
                      "double a_pf_d = exp(-1.0 / (st->sr * 0.030));\n    double b_pf_d = 1.0 - a_pf_d;\n    float b_pf_f = (float)b_pf_d;\n    double pfc[5] = { b_pf_d, 0.0, 0.0, -a_pf_d, 0.0 };"))
