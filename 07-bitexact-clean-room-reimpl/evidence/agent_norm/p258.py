import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# Check exact L_m for L_in = -26.00 dBFS 1 kHz stereo sine!
lib_d = ctypes.CDLL(str(SCRATCH / "libp227_diag.dylib"))
lib_d.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib_d.norm_create.restype = ctypes.c_void_p
lib_d.norm_destroy.argtypes = [ctypes.c_void_p]
lib_d.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib_d.set_p227.argtypes = [ctypes.c_int, ctypes.c_int]
lib_d.get_p227.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double)]

SR = 48000
a26 = 10.0**(-26.0/20.0)
x0 = array.array("f", [0.0]*(2*20*4096))
for i in range(20*4096):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*a26
    x0[2*i] = x0[2*i+1] = s
out0 = array.array("f", [0.0])*len(x0)
lib_d.set_p227(1, 0)
st = lib_d.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
lib_d.norm_process_interleaved(st, (ctypes.c_float*len(x0)).from_buffer(x0), (ctypes.c_float*len(out0)).from_buffer(out0), 20*4096, 512)
lib_d.norm_destroy(st)
buf = (ctypes.c_double*10)()
lib_d.get_p227(18, buf)
print(f"Exact our L_m for -26.00 dBFS 1 kHz stereo sine: {buf[0]:.6f} (so L_m - L_in = {buf[0] + 26.0:+.6f} dB)")

# Build configurable test library testing:
# - g_bmode: 0=round(center 0.0), 1=floor(upper +0.1), 2=floor(center +0.05), 3=floor(lower 0.0), 4=ceil(center 0.0)
#   Notice: floor(L) with bin_p = -70 + 0.1*(j+1) is IDENTICAL to ceil(L) with bin_p = -70 + 0.1*j!
# - g_bimode: 0=same as bmode, 1=round, 2=floor
# - g_rmode: 0=Wle/Wgt(0->2), 1=Wle/Wgt(0->5), 2=Wlt/Wgt(skip b_I, 0->5), 3=Wlt/Wgt(skip b_I, 0->2 at k=4?)
# - g_tmode: 0=R_lin, 1=R_pow(1.01,3.12,1.3), 2=cdf_pow(0.45,0.76,2.7)
c_mod = c_src.replace(
    "#define DET3_HIST_BINS  701 /* -70.0 .. 0.0 LKFS in 0.1 dB bins */",
    """#define DET3_HIST_BINS  701
static int g_bmode = 0;   /* 0:round(0.0), 1:floor(+0.1), 2:floor(+0.05), 3:floor(0.0) */
static int g_bimode = 0;  /* 0:same, 1:round, 2:floor */
static int g_rmode = 0;   /* 0:Wle/Wgt(0->2), 1:Wle/Wgt(0->5), 2:Wlt/Wgt(0->5), 3:Wlt/Wgt(Wgt==0&&Wlt==0->5, Wgt==0&&Wlt>0->2) */
static int g_tmode = 0;   /* 0:R_lin, 1:R_pow, 2:cdf_pow */
static double g_R0 = 1.25, g_R1 = 3.35;
static double g_k_off = 0.0; /* optional offset added to L_m & L_gate_ref (e.g. +0.021 or +0.0) */
static int my_l2bin(double L, int bm) {
    int b;
    if (bm == 0) b = (int)llround((L + 70.0) * 10.0);
    else b = (int)floor((L + 70.0) * 10.0);
    if (b < 0) return 0;
    if (b >= DET3_HIST_BINS) return DET3_HIST_BINS - 1;
    return b;
}"""
).replace(
    """    for (int j = 0; j < DET3_HIST_BINS; j++) {
        double Lj = -70.0 + 0.1 * (double)j;
        st->bin_p[j] = pow(10.0, (Lj + 0.691) / 10.0);
    }
    st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = 1.0 / dt4k; /* W_init = 1.0 s / (4096/sr) = 11.71875 */""",
    """    double boff = (g_bmode == 1) ? 0.1 : ((g_bmode == 2) ? 0.05 : 0.0);
    for (int j = 0; j < DET3_HIST_BINS; j++) {
        double Lj = -70.0 + 0.1 * (double)j + boff;
        st->bin_p[j] = pow(10.0, (Lj + 0.691) / 10.0);
    }
    int b_init = (g_bmode == 1) ? my_l2bin(st->exp_reset_lkfs - 0.05, 1) : my_l2bin(st->exp_reset_lkfs, g_bmode);
    st->hist_w[b_init] = 1.0 / dt4k;"""
).replace(
    "    double L_m = 10.0 * log10(p_m > 1e-18 ? p_m : 1e-18) - 0.691;",
    "    double L_m = 10.0 * log10(p_m > 1e-18 ? p_m : 1e-18) - 0.691 + g_k_off;"
).replace(
    "    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;",
    "    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691 + g_k_off;"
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
    """        int b_min = my_l2bin(L_gate_ref - 20.0, g_bmode);
        int b_m = my_l2bin(L_m, g_bmode);
        int bim = (g_bimode == 0) ? g_bmode : ((g_bimode == 1) ? 0 : 1);
        int b_I = (g_bmode == 1 && g_bimode == 0) ? my_l2bin(st->L_I - 0.1, 1) : my_l2bin(st->L_I, bim);
        double Wlt = 0.0, Wgt = 0.0, Wbi = st->hist_w[b_I];
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (j < b_I) Wlt += st->hist_w[j];
            else if (j > b_I) Wgt += st->hist_w[j];
        }
        double num = (g_rmode >= 2) ? Wlt : (Wlt + Wbi);
        double den = Wgt;
        double tau = 5.0;
        if (den <= 1e-12) {
            if (g_rmode == 0 && num > 1e-12) tau = 2.0;
            else if (g_rmode == 3 && Wlt > 1e-12) tau = 2.0;
            else tau = 5.0;
        } else {
            double R = num / den;
            double cdf = num / (num + den);
            if (g_tmode == 0) {
                if (R >= g_R1) tau = 2.0;
                else if (R > g_R0) tau = 5.0 - 3.0 * (R - g_R0) / (g_R1 - g_R0);
            } else if (g_tmode == 1) {
                if (R >= g_R1) tau = 2.0;
                else if (R > g_R0) tau = 5.0 - 3.0 * pow((R - g_R0) / (g_R1 - g_R0), 1.30);
            } else {
                if (cdf >= 0.76) tau = 2.0;
                else if (cdf > 0.45) tau = 5.0 - 3.0 * pow((cdf - 0.45) / (0.76 - 0.45), 2.70);
            }
        }
        double dec = exp(-dt4k / tau);
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) st->hist_w[j] *= dec;
        }
        st->hist_w[b_m] += 1.0;"""
).replace(
    """            if (st->L_I > st->L_d3_track) {
                if ((L_fast - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }""",
    """            if (st->L_I > st->L_d3_track) {
                if ((L_fast - 2.0) > st->L_d3_track) {
                    st->L_d3_track = (st->L_I < (L_fast - 2.0)) ? st->L_I : (L_fast - 2.0);
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }"""
) + """
void set_p258(int bm, int bim, int rm, int tm, double r0, double r1, double ko) {
    g_bmode=bm; g_bimode=bim; g_rmode=rm; g_tmode=tm; g_R0=r0; g_R1=r1; g_k_off=ko;
}
"""
c_path = SCRATCH / "p258_test.c"; so_path = SCRATCH / "libp258_test.dylib"
c_path.write_text(c_mod)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p258.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double]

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

tests = [
    ("0:round,Wle,R[1.25,3.35]",       0, 0, 0, 0, 1.25, 3.35, 0.0),
    ("1:flr+0.1,Wle,R[1.25,3.35]",     1, 0, 0, 0, 1.25, 3.35, 0.0),
    ("1:flr+0.1,Wlt,R[1.27,3.18]",     1, 0, 2, 0, 1.27, 3.18, 0.0),
    ("1:flr+0.1,Wlt3,R[1.27,3.18]",    1, 0, 3, 0, 1.27, 3.18, 0.0),
    ("2:flr+0.05,Wle,R[1.25,3.35]",    2, 0, 0, 0, 1.25, 3.35, 0.0),
    ("2:flr+0.05,Wlt,R[1.27,3.18]",    2, 0, 2, 0, 1.27, 3.18, 0.0),
    ("2:flr+0.05,Wlt,R[1.27,3.18]+.02",2, 0, 2, 0, 1.27, 3.18, 0.021),
    ("3:flr+0.0,Wle,R[1.25,3.35]",     3, 0, 0, 0, 1.25, 3.35, 0.0),
    ("3:flr+0.0,Wlt,R[1.27,3.18]+.05", 3, 0, 2, 0, 1.27, 3.18, 0.05),
    ("2:flr+0.05,Wlt3,Rpow",           2, 0, 3, 1, 1.01, 3.12, 0.0),
    ("1:flr+0.1,Wlt3,Rpow",            1, 0, 3, 1, 1.01, 3.12, 0.0),
    ("2:flr+0.05,Wlt,R[1.25,3.35]",    2, 0, 2, 0, 1.25, 3.35, 0.0),
    ("1:flr+0.1,Wlt,R[1.25,3.35]",     1, 0, 2, 0, 1.25, 3.35, 0.0),
]
print(f"{'Mode':32s} | {'mean':>5s} | {'sys':>5s} {'spc':>5s} {'mus':>5s} {'str':>5s} {'spn':>5s} | {'sd':>5s} {'rg':>5s} {'up':>5s} {'3l':>5s}")
for lbl, bm, bim, rm, tm, r0, r1, ko in tests:
    lib.set_p258(bm, bim, rm, tm, r0, r1, ko)
    snrs = [oracle.compare_f32(ref, run_m(xin, 512))["snr_db"] for _, xin, ref in loaded]
    sd = oracle.compare_f32(y_sd, run_m(x_sd, 512))["snr_db"]
    rg = oracle.compare_f32(y_rg, run_m(x_rg, 512))["snr_db"]
    up = oracle.compare_f32(y_up, run_m(x_up, 512, -28.0))["snr_db"]
    l3 = oracle.compare_f32(y_3l, run_m(x_3l, 512, -14.0))["snr_db"]
    print(f"{lbl:32s} | {sum(snrs)/5:5.2f} | " + " ".join(f"{s:5.2f}" for s in snrs) + f" | {sd:5.2f} {rg:5.2f} {up:5.2f} {l3:5.2f}")
