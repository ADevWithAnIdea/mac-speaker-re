import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000; dt4k = 4096.0/SR
def bspline3(u):
    a = abs(u)
    if a < 1.0: return 2.0/3.0 - a*a + 0.5*a*a*a
    if a < 2.0: t = 2.0 - a; return t*t*t/6.0
    return 0.0
def pwl(L):
    if L <= -29.0: return 8.0
    if L <= -12.0: return -(8.0/17.0)*(L+12.0)
    return -(2.0/12.0)*(L+12.0)
def eval_bs(L):
    k0 = math.floor((L+12.0)/5.5)
    return sum(pwl(-12.0+5.5*k)*bspline3((L-(-12.0+5.5*k))/5.5) for k in range(k0-1, k0+3))
def inv_bs(gdb):
    lo, hi = -45.0, 20.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if eval_bs(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

print("=== 1. EXACT HISTOGRAM BIN EDGE & CENTER PROBE (-20.10 .. -19.90 dBFS in 0.02 dB steps) ===")
# Use -14(40) -> L_test(120) with p28=-14.0, read Lo at k=150 (pure B3, sensitive to bin_p of L_test!)
k1, k2 = 40, 120; a14 = 10.0**(-14.0/20.0)
for step in range(-6, 7):
    L_in = -20.0 + 0.02 * step
    # True LKFS of 1 kHz stereo sine at L_in dBFS is L_in - 0.0212 dB!
    a2 = 10.0**(L_in/20.0)
    x = array.array("f", [0.0]*(2*(k1+k2)*4096))
    for i in range((k1+k2)*4096):
        s = math.sin(2.0*math.pi*1000.0*i/SR)*(a14 if i < k1*4096 else a2)
        x[2*i] = x[2*i+1] = s
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    b = 155*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
    er = sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))
    Lo = inv_bs(10*math.log10(er/ei))
    print(f"  L_in={L_in:7.2f} (L_m≈{L_in-0.021:7.3f}) -> Lo(k=155) = {Lo:9.5f}")

print("\n=== 2. CHECK d0 vs d1 AND EXACT tau(cdf) SHAPES ON ALL 5 TRACKS + 4 SYNTHETICS ===")
SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

c_mod = c_src.replace(
    "#define DET3_HIST_BINS  701 /* -70.0 .. 0.0 LKFS in 0.1 dB bins */",
    """#define DET3_HIST_BINS  701
static int g_tmode = 0;
/* 0: d0 old R[1.25,3.35]
 * 1: d0 R[1.27,3.18]
 * 2: d0 cdf_pow(0.45, 0.76, 2.7)
 * 3: d0 R_pow(1.01, 3.12, 1.30)
 * 4: d1 (delay 1 step, Wgt==0 -> 5.0) R_pow(0.95, 2.97, 1.25)
 * 5: d1 c^6 on [0.5, 0.75]
 * 6: d1 cdf_pow(0.45, 0.752, 2.4)
 * 7: d0 R_pow(1.00, 3.15, 1.30) with Wgt==0->5.0
 * 8: d0 cdf_pow(0.45, 0.76, 2.7) with Wgt==0->5.0
 * 9: d0 R_pow(1.00, 3.15, 1.30) post_nd
 * 10: d0 cdf_pow(0.45, 0.76, 2.7) post_nd
 * 11: d1 c^6 on [0.5, 0.75] with Wgt==0->2.0 at k=4 only? (init prev_tau=5.0, post-push cdf)
 */
static double g_prev_tau = 5.0;
static double eval_tau(double cdf, int tm) {
    if (tm == 0) {
        if (cdf >= 0.9999) return 2.0;
        double R = cdf / (1.0 - cdf);
        if (R >= 3.35) return 2.0;
        if (R > 1.25) return 5.0 - 3.0 * (R - 1.25) / (3.35 - 1.25);
        return 5.0;
    } else if (tm == 1) {
        if (cdf >= 0.9999) return 2.0;
        double R = cdf / (1.0 - cdf);
        if (R >= 3.18) return 2.0;
        if (R > 1.27) return 5.0 - 3.0 * (R - 1.27) / (3.18 - 1.27);
        return 5.0;
    } else if (tm == 2 || tm == 8 || tm == 10) {
        if (cdf >= 0.76) return 2.0;
        if (cdf <= 0.45) return 5.0;
        return 5.0 - 3.0 * pow((cdf - 0.45) / (0.76 - 0.45), 2.7);
    } else if (tm == 3 || tm == 7 || tm == 9) {
        if (cdf >= 0.9999) return 2.0;
        double R = cdf / (1.0 - cdf);
        if (R >= 3.12) return 2.0;
        if (R <= 1.01) return 5.0;
        return 5.0 - 3.0 * pow((R - 1.01) / (3.12 - 1.01), 1.30);
    } else if (tm == 4) {
        if (cdf >= 0.9999) return 5.0;
        double R = cdf / (1.0 - cdf);
        if (R >= 2.97) return 2.0;
        if (R <= 0.95) return 5.0;
        return 5.0 - 3.0 * pow((R - 0.95) / (2.97 - 0.95), 1.25);
    } else if (tm == 5 || tm == 11) {
        if (cdf >= 0.9999) return (tm == 11) ? 2.0 : 5.0;
        if (cdf >= 0.75) return 2.0;
        if (cdf <= 0.50) return 5.0;
        double a = pow(0.50, 6.0), b = pow(0.75, 6.0);
        return 5.0 - 3.0 * (pow(cdf, 6.0) - a) / (b - a);
    } else if (tm == 6) {
        if (cdf >= 0.9999) return 5.0;
        if (cdf >= 0.752) return 2.0;
        if (cdf <= 0.45) return 5.0;
        return 5.0 - 3.0 * pow((cdf - 0.45) / (0.752 - 0.45), 2.4);
    }
    return 5.0;
}"""
).replace(
    "    st->L_det3 = st->exp_reset_lkfs;",
    "    st->L_det3 = st->exp_reset_lkfs;\n    g_prev_tau = 5.0;"
).replace(
    """        int b_min = det3_l2bin(L_gate_ref - 20.0);
        int b_I = det3_l2bin(st->L_I);
        double Wtot = 0.0, Wle = 0.0;
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            Wtot += st->hist_w[j];
            if (j <= b_I) Wle += st->hist_w[j];
        }
        double cdf = (Wtot > 1e-12) ? (Wle / Wtot) : 0.0;
        double tau = 5.0;
        if (cdf >= 0.9999) {
            tau = 2.0;
        } else {
            double R = cdf / (1.0 - cdf);
            if (R >= 3.35) {
                tau = 2.0;
            } else if (R > 1.25) {
                tau = 5.0 - 3.0 * (R - 1.25) / (3.35 - 1.25);
            }
        }
        double dec = exp(-dt4k / tau);
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) st->hist_w[j] *= dec;
        }
        st->hist_w[det3_l2bin(L_m)] += 1.0;""",
    """        int b_min = det3_l2bin(L_gate_ref - 20.0);
        int b_m = det3_l2bin(L_m);
        int b_I = det3_l2bin(st->L_I);
        double tau = 5.0;
        int is_d1 = (g_tmode == 4 || g_tmode == 5 || g_tmode == 6 || g_tmode == 11);
        double Wtot = 0.0, Wle = 0.0;
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            Wtot += st->hist_w[j];
            if (j <= b_I) Wle += st->hist_w[j];
        }
        if (g_tmode == 9 || g_tmode == 10) {
            Wtot += 1.0;
            if (b_m <= b_I) Wle += 1.0;
        }
        double cdf = (Wtot > 1e-12) ? (Wle / Wtot) : 0.0;
        if (is_d1) {
            tau = g_prev_tau;
            g_prev_tau = eval_tau(cdf, g_tmode);
        } else {
            if ((g_tmode == 7 || g_tmode == 8) && cdf >= 0.9999) tau = 5.0;
            else tau = eval_tau(cdf, g_tmode);
        }
        double dec = exp(-dt4k / tau);
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) st->hist_w[j] *= dec;
        }
        st->hist_w[b_m] += 1.0;"""
).replace(
    """            if (st->L_I <= st->L_d3_track) {
                st->L_d3_track = st->L_I;
            } else if (L_fast - 2.0 >= st->L_I) {
                st->L_d3_track = st->L_I;
            }""",
    """            if (st->L_I <= st->L_d3_track) {
                st->L_d3_track = st->L_I;
            } else if (L_fast - 2.0 > st->L_d3_track) {
                st->L_d3_track = (st->L_I < L_fast - 2.0) ? st->L_I : (L_fast - 2.0);
            }"""
) + """
void set_p250(int tm) { g_tmode = tm; }
"""
c_path = SCRATCH / "p250_test.c"; so_path = SCRATCH / "libp250_test.dylib"
c_path.write_text(c_mod)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p250.argtypes = [ctypes.c_int]

def run_m(x, bs=512, p28=-18.0):
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, bs)
    lib.norm_destroy(st)
    return out

tracks = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
loaded = [(t, oracle.read_f32(oracle.CAPTURES_DIR/f"{t}_v100_Poff/00_in.f32"),
              oracle.read_f32(oracle.CAPTURES_DIR/f"{t}_v100_Poff/01_Norm.f32")) for t in tracks]

n_seg = 120 * 4096; a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0); a54 = 10.0**(-54.0/20.0)
a28 = 10.0**(-28.0/20.0); a22 = 10.0**(-22.0/20.0); a20 = 10.0**(-20.0/20.0); a30 = 10.0**(-30.0/20.0)
x_sd = array.array("f", [0.0]*(2*2*n_seg)); x_rg = array.array("f", [0.0]*(2*2*n_seg))
x_up = array.array("f", [0.0]*(2*2*n_seg)); x_3l = array.array("f", [0.0]*(2*240*4096))
for i in range(2*n_seg):
    s = math.sin(2.0*math.pi*1000.0*i/SR)
    x_sd[2*i] = x_sd[2*i+1] = s * (a14 if i < n_seg else a34)
    x_rg[2*i] = x_rg[2*i+1] = s * (a14 if i < n_seg else a54)
    x_up[2*i] = x_up[2*i+1] = s * (a28 if i < n_seg else a22)
    k = i // 4096; x_3l[2*i] = x_3l[2*i+1] = s * (a14 if k < 96 else (a20 if k < 144 else a30))
y_sd = oracle.run_box("Norm", x_sd, 2, block_size=512)
y_rg = oracle.run_box("Norm", x_rg, 2, block_size=512)
y_up = oracle.run_box("Norm", x_up, 2, block_size=512, overrides=[("Norm", 28, -28.0)])
y_3l = oracle.run_box("Norm", x_3l, 2, block_size=512, overrides=[("Norm", 28, -14.0)])

labels = [
    (0, "0:d0 old R[1.25,3.35]"),
    (1, "1:d0 R[1.27,3.18]"),
    (2, "2:d0 cdf_pow(.45,.76,2.7)"),
    (3, "3:d0 R_pow(1.01,3.12,1.3)"),
    (4, "4:d1 R_pow(.95,2.97,1.25)"),
    (5, "5:d1 c^6[.5,.75](0->5)"),
    (6, "6:d1 cdf_pow(.45,.752,2.4)"),
    (7, "7:d0 R_pow(0->5)"),
    (8, "8:d0 cdf_pow(0->5)"),
    (9, "9:d0 R_pow post_nd"),
    (10, "10:d0 cdf_pow post_nd"),
    (11, "11:d1 c^6[.5,.75](0->2)"),
]
print(f"{'Mode':28s} | {'mean':>5s} | {'sys':>5s} {'spc':>5s} {'mus':>5s} {'str':>5s} {'spn':>5s} | {'sd':>5s} {'rg':>5s} {'up':>5s} {'3l':>5s}")
for tm, lbl in labels:
    lib.set_p250(tm)
    snrs = [oracle.compare_f32(ref, run_m(xin, 512))["snr_db"] for _, xin, ref in loaded]
    sd = oracle.compare_f32(y_sd, run_m(x_sd, 512))["snr_db"]
    rg = oracle.compare_f32(y_rg, run_m(x_rg, 512))["snr_db"]
    up = oracle.compare_f32(y_up, run_m(x_up, 512, -28.0))["snr_db"]
    l3 = oracle.compare_f32(y_3l, run_m(x_3l, 512, -14.0))["snr_db"]
    print(f"{lbl:28s} | {sum(snrs)/5:5.2f} | " + " ".join(f"{s:5.2f}" for s in snrs) + f" | {sd:5.2f} {rg:5.2f} {up:5.2f} {l3:5.2f}")
