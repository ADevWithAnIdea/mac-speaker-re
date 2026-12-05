import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# Test static curve f32/f64 variants & Branch 1/2 sidechain f32/f64 variants!
c_mod = c_src.replace(
    "#define DET3_HIST_BINS  701 /* -70.0 .. 0.0 LKFS in 0.1 dB bins */",
    """#define DET3_HIST_BINS  701
static int g_gmode = 0;  /* 0:double pow, 1:expf(gdb*(float)(LN10/20)), 2:powf(10,gdb/20), 3:exp2f(gdb*(float)(log2(10)/20)), 4:f32 spline + expf, 5:f32 spline + powf, 6:expf(gdb*0.11512925464970229f) */
static int g_pfmode = 0; /* 0:double a_pf, 1:float expf(-1/(0.03f*sr)), 2:float b0=1.0f-af, 3:f32 log10f in B1/B2, 4:f32 tau_ad & expf in B1 */
static float bspline3_f32(float u) {
    float a = fabsf(u);
    if (a < 1.0f) return (2.0f/3.0f) - a*a + 0.5f*a*a*a;
    if (a < 2.0f) { float t = 2.0f - a; return t*t*t / 6.0f; }
    return 0.0f;
}
static float pwl_f32(float L, float t, float mg, float ur, float dr) {
    float c_lo = t - mg - ur;
    if (L <= c_lo) return mg;
    if (L <= t) return -(mg / (mg + ur)) * (L - t);
    return -((12.0f - dr) / 12.0f) * (L - t);
}
static float eval_bs_f32(float L, float h, float t, float mg, float ur, float dr) {
    int k0 = (int)floorf((L - t) / h);
    float s = 0.0f;
    for (int k = k0 - 1; k <= k0 + 2; k++) {
        float xk = t + h * (float)k;
        s += pwl_f32(xk, t, mg, ur, dr) * bspline3_f32((L - xk) / h);
    }
    return s;
}
static float db2lin_mode(double L, double h, double t, double mg, double ur, double dr, double og, int gm) {
    if (gm == 4 || gm == 5) {
        float gf = eval_bs_f32((float)L, (float)h, (float)t, (float)mg, (float)ur, (float)dr);
        if (gm == 4) return expf(gf * (float)(M_LN10 / 20.0)) * (float)og;
        return powf(10.0f, gf / 20.0f) * (float)og;
    }
    double gdb = eval_bspline_curve(L, h, t, mg, ur, dr);
    if (gm == 0) return (float)(pow(10.0, gdb / 20.0) * og);
    if (gm == 1) return expf((float)gdb * (float)(M_LN10 / 20.0)) * (float)og;
    if (gm == 2) return powf(10.0f, (float)gdb / 20.0f) * (float)og;
    if (gm == 3) return exp2f((float)gdb * (float)(3.3219280948873623 / 20.0)) * (float)og;
    if (gm == 6) return (float)(exp(gdb * (M_LN10 / 20.0)) * og);
    return (float)(pow(10.0, gdb / 20.0) * og);
}"""
).replace(
    """    double a_pf = exp(-1.0 / (0.030 * st->sr));
    double pf_c[5] = { 1.0 - a_pf, 0.0, 0.0, -a_pf, 0.0 };""",
    """    double a_pf = (g_pfmode == 1 || g_pfmode == 2) ? (double)expf(-1.0f / (0.030f * (float)st->sr)) : exp(-1.0 / (0.030 * st->sr));
    double b0_pf = (g_pfmode == 2) ? (double)(1.0f - (float)a_pf) : (1.0 - a_pf);
    double pf_c[5] = { b0_pf, 0.0, 0.0, -a_pf, 0.0 };"""
).replace(
    """    double gdb_init = st->enable_comp
        ? eval_bspline_curve(st->exp_reset_lkfs, st->bspline_h, st->target_lkfs,
                             st->max_gain_db, st->up_range_db, st->dn_range_db)
        : 0.0;
    float g_init = (float)(pow(10.0, gdb_init / 20.0) * st->output_gain_lin);""",
    """    float g_init = st->enable_comp
        ? db2lin_mode(st->exp_reset_lkfs, st->bspline_h, st->target_lkfs,
                      st->max_gain_db, st->up_range_db, st->dn_range_db, st->output_gain_lin, g_gmode)
        : (float)st->output_gain_lin;"""
).replace(
    """        double gdb = (st->enable_comp && !st->hold_adaptation)
            ? eval_bspline_curve(st->L_eff, st->bspline_h, st->target_lkfs,
                                 st->max_gain_db, st->up_range_db, st->dn_range_db)
            : 0.0;
        float u = (float)(pow(10.0, gdb / 20.0) * st->output_gain_lin);""",
    """        float u = (st->enable_comp && !st->hold_adaptation)
            ? db2lin_mode(st->L_eff, st->bspline_h, st->target_lkfs,
                          st->max_gain_db, st->up_range_db, st->dn_range_db, st->output_gain_lin, g_gmode)
            : (float)st->output_gain_lin;"""
).replace(
    """                double Lf1 = 10.0 * log10(pf > 1e-12 ? pf : 1e-12) - 1.0;
                double Lf8 = Lf1 - 7.0;
                double dt_c = (double)(hop64_cnt * 64) / st->sr;
                if (Lf8 > -70.0) {
                    double alpha_ad = dt_c / 0.64;
                    if (alpha_ad > 1.0) alpha_ad = 1.0;
                    st->det1_tau += alpha_ad * (0.064 - st->det1_tau);
                }
                if (Lf8 >= st->L_det1) {
                    st->L_det1 = Lf8;
                } else if (Lf1 < st->L_det1) {
                    st->L_det1 += (1.0 - exp(-dt_c / st->det1_tau)) * (Lf1 - st->L_det1);
                }""",
    """                double Lf1 = (g_pfmode >= 3) ? (double)(10.0f * log10f(pf > 1e-12 ? (float)pf : 1e-12f) - 1.0f) : (10.0 * log10(pf > 1e-12 ? pf : 1e-12) - 1.0);
                double Lf8 = Lf1 - 7.0;
                double dt_c = (double)(hop64_cnt * 64) / st->sr;
                if (Lf8 > -70.0) {
                    double alpha_ad = dt_c / 0.64;
                    if (alpha_ad > 1.0) alpha_ad = 1.0;
                    st->det1_tau += alpha_ad * (0.064 - st->det1_tau);
                }
                if (Lf8 >= st->L_det1) {
                    st->L_det1 = Lf8;
                } else if (Lf1 < st->L_det1) {
                    double c1 = (g_pfmode == 4) ? (double)(1.0f - expf(-(float)dt_c / (float)st->det1_tau)) : (1.0 - exp(-dt_c / st->det1_tau));
                    st->L_det1 += c1 * (Lf1 - st->L_det1);
                }"""
) + """
void set_p273(int gm, int pm) { g_gmode=gm; g_pfmode=pm; }
"""
c_path = SCRATCH / "p273_test.c"; so_path = SCRATCH / "libp273_test.dylib"
c_path.write_text(c_mod)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p273.argtypes = [ctypes.c_int, ctypes.c_int]

def run_m(x, bs=512, p28=-18.0):
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, bs)
    lib.norm_destroy(st)
    return out

SR = 48000; DC = 1.0/65536.0
print("=== 1. STATIC CURVE 13-KNOT SWEEP (bs=512) ===")
knots = [-40.0, -35.0, -29.0, -24.0, -20.0, -18.0, -15.0, -12.0, -10.0, -6.0, -3.0, -1.0, 0.0]
x_dc = array.array("f", [DC]*(2*1024))
refs_k = [oracle.run_box("Norm", x_dc, 2, block_size=512, overrides=[("Norm", 28, L)]) for L in knots]
for gm, lbl in [(0,"f64 pow"),(1,"f64+expf"),(2,"f64+powf"),(3,"f64+exp2f"),(4,"f32+expf"),(5,"f32+powf"),(6,"f64+exp")]:
    lib.set_p273(gm, 0)
    ulps = [oracle.compare_f32(r, run_m(x_dc, 512, L))["max_ulp"] for r, L in zip(refs_k, knots)]
    z = sum(1 for u in ulps if u == 0)
    print(f"  {lbl:10s}: {z:2d}/13 0-ULP | max={max(ulps)}u | ulps={ulps}")

print("\n=== 2. BRANCH 1 ONSET (80Hz, 1kHz, 4kHz) & RELEASE (bs=512) ===")
x_80 = array.array("f", [0.0]*(2*4096))
x_1k = array.array("f", [0.0]*(2*4096))
x_4k = array.array("f", [0.0]*(2*4096))
for i in range(4096):
    x_80[2*i] = math.sin(2*math.pi*80.0*i/SR); x_80[2*i+1] = DC
    x_1k[2*i] = math.sin(2*math.pi*1000.0*i/SR); x_1k[2*i+1] = DC
    x_4k[2*i] = math.sin(2*math.pi*4000.0*i/SR); x_4k[2*i+1] = DC
r80 = oracle.run_box("Norm", x_80, 2, block_size=512)
r1k = oracle.run_box("Norm", x_1k, 2, block_size=512)
r4k = oracle.run_box("Norm", x_4k, 2, block_size=512)
# Cold release 0 -> -60 dBFS
x_rel = array.array("f", [0.0]*(2*16384))
for i in range(16384):
    a = 1.0 if i < 2048 else 1e-3
    x_rel[2*i] = math.sin(2*math.pi*1000.0*i/SR)*a; x_rel[2*i+1] = DC
r_rel = oracle.run_box("Norm", x_rel, 2, block_size=512)

for pm, lbl in [(0,"f64 all"),(1,"f32 a_pf"),(2,"f32 a_pf+b0"),(3,"f32 log10f"),(4,"f32 log10f+expf")]:
    lib.set_p273(1, pm)
    c80 = oracle.compare_f32(r80, run_m(x_80, 512))
    c1k = oracle.compare_f32(r1k, run_m(x_1k, 512))
    c4k = oracle.compare_f32(r4k, run_m(x_4k, 512))
    crel = oracle.compare_f32(r_rel, run_m(x_rel, 512))
    print(f"  {lbl:16s} | 80Hz={c80['snr_db']:.2f}({c80['max_ulp']}u) 1k={c1k['snr_db']:.2f}({c1k['max_ulp']}u) 4k={c4k['snr_db']:.2f}({c4k['max_ulp']}u) rel={crel['snr_db']:.2f}({crel['max_ulp']}u)")
