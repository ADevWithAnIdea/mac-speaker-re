import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# Test:
# - dec formula: 0=exp(-dt4k/tau), 1=1-dt4k/tau, 2=1/(1+dt4k/tau)
# - tau_min (e.g. 2.0, 1.98, 1.95) & tau_max (5.0, 4.95)
# - R0, R1, tshape (0=R_lin, 1=R_pow(1.25), 2=cdf_pow(0.45,0.76,2.7))
# - W_init exact value (11.71875 * ws)
# - unlock ref: 0=p_fast, 1=mean_48samp(1ms, zero 2kHz ripple!), 2=mean_96samp(2ms)
c_mod = c_src.replace(
    "#define DET3_HIST_BINS  701 /* -70.0 .. 0.0 LKFS in 0.1 dB bins */",
    """#define DET3_HIST_BINS  701
static double g_scale = 10.01;
static int g_dmode = 0;  /* 0:exp, 1:1-dt/tau, 2:1/(1+dt/tau) */
static int g_tshape = 0; /* 0:R_lin, 1:R_pow(1.3), 2:cdf_pow(0.45,0.76,2.7) */
static double g_R0 = 1.27, g_R1 = 3.18;
static double g_tmin = 2.0, g_tmax = 5.0;
static double g_ws = 0.960;
static int g_rmode = 2; /* 2:Wlt(0->5), 3:Wlt(k==4->2), 5:Wlt(k==4||5->2) */
static int my_l2bin(double L) {
    int b = 700 + (int)llround(L * g_scale);
    if (b < 0) return 0;
    if (b >= DET3_HIST_BINS) return DET3_HIST_BINS - 1;
    return b;
}"""
).replace(
    "    st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = 1.0 / dt4k; /* W_init = 1.0 s / (4096/sr) = 11.71875 */",
    "    st->hist_w[my_l2bin(st->exp_reset_lkfs)] = (1.0 / dt4k) * g_ws;"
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
    """        int b_min = my_l2bin(L_gate_ref - 20.0);
        int b_m = my_l2bin(L_m);
        int b_I = my_l2bin(st->L_I);
        double Wlt = 0.0, Wgt = 0.0;
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (j < b_I) Wlt += st->hist_w[j];
            else if (j > b_I) Wgt += st->hist_w[j];
        }
        double tau = g_tmax;
        if (g_rmode == 3 && st->det3_k == 4) {
            tau = g_tmin;
        } else if (g_rmode == 5 && (st->det3_k == 4 || st->det3_k == 5)) {
            tau = g_tmin;
        } else if (Wgt > 1e-12) {
            double R = Wlt / Wgt;
            double cdf = Wlt / (Wlt + Wgt);
            if (g_tshape == 0) {
                if (R >= g_R1) tau = g_tmin;
                else if (R > g_R0) tau = g_tmax - (g_tmax - g_tmin) * (R - g_R0) / (g_R1 - g_R0);
            } else if (g_tshape == 1) {
                if (R >= g_R1) tau = g_tmin;
                else if (R > g_R0) tau = g_tmax - (g_tmax - g_tmin) * pow((R - g_R0) / (g_R1 - g_R0), 1.30);
            } else {
                if (cdf >= 0.76) tau = g_tmin;
                else if (cdf > 0.45) tau = g_tmax - (g_tmax - g_tmin) * pow((cdf - 0.45) / (0.76 - 0.45), 2.70);
            }
        }
        double dec = (g_dmode == 0) ? exp(-dt4k / tau) : ((g_dmode == 1) ? (1.0 - dt4k / tau) : (1.0 / (1.0 + dt4k / tau)));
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
void set_p268(int dm, int ts, int rm, double r0, double r1, double tmin, double tmax, double ws) {
    g_dmode=dm; g_tshape=ts; g_rmode=rm; g_R0=r0; g_R1=r1; g_tmin=tmin; g_tmax=tmax; g_ws=ws;
}
"""
c_path = SCRATCH / "p268_test.c"; so_path = SCRATCH / "libp268_test.dylib"
c_path.write_text(c_mod)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p268.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]

def run_m(x, bs=512, p28=-18.0):
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, bs)
    lib.norm_destroy(st)
    return out

SR = 48000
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
    ("exp   R[1.27,3.18] ws=0.960",     0, 0, 2, 1.27, 3.18, 2.00, 5.00, 0.960),
    ("euler R[1.27,3.18] ws=1.000",     1, 0, 2, 1.27, 3.18, 2.00, 5.00, 1.000),
    ("euler R[1.27,3.18] ws=0.975",     1, 0, 2, 1.27, 3.18, 2.00, 5.00, 0.975),
    ("euler R[1.27,3.18] ws=0.966",     1, 0, 2, 1.27, 3.18, 2.00, 5.00, 0.9664),
    ("euler R[1.27,3.18] ws=0.960",     1, 0, 2, 1.27, 3.18, 2.00, 5.00, 0.960),
    ("euler R[1.27,3.18] ws=0.955",     1, 0, 2, 1.27, 3.18, 2.00, 5.00, 0.955),
    ("euler k4=2         ws=1.000",     1, 0, 3, 1.27, 3.18, 2.00, 5.00, 1.000),
    ("exp   k4=2         ws=1.000",     0, 0, 3, 1.27, 3.18, 2.00, 5.00, 1.000),
    ("exp   k4=2,k5=2    ws=1.000",     0, 0, 5, 1.27, 3.18, 2.00, 5.00, 1.000),
    ("exp   Rpow         ws=0.960",     0, 1, 2, 1.01, 3.12, 2.00, 5.00, 0.960),
    ("exp   cdfpow       ws=0.960",     0, 2, 2, 1.00, 3.00, 2.00, 5.00, 0.960),
    ("exp   t=1.98,4.95  ws=0.960",     0, 0, 2, 1.27, 3.18, 1.98, 4.95, 0.960),
    ("exp   t=1.98,4.95  ws=0.966",     0, 0, 2, 1.27, 3.18, 1.98, 4.95, 0.9664),
    ("exp   t=1.98,4.95  ws=0.975",     0, 0, 2, 1.27, 3.18, 1.98, 4.95, 0.975),
]
print(f"{'Mode':30s} | {'mean':>5s} | {'sys':>5s} {'spc':>5s} {'mus':>5s} {'str':>5s} {'spn':>5s} | {'sd':>5s} {'rg':>5s} {'up':>5s} {'3l':>5s}")
for lbl, dm, ts, rm, r0, r1, tmin, tmax, ws in tests:
    lib.set_p268(dm, ts, rm, r0, r1, tmin, tmax, ws)
    snrs = [oracle.compare_f32(ref, run_m(xin, 512))["snr_db"] for _, xin, ref in loaded]
    sd = oracle.compare_f32(y_sd, run_m(x_sd, 512))["snr_db"]
    rg = oracle.compare_f32(y_rg, run_m(x_rg, 512))["snr_db"]
    up = oracle.compare_f32(y_up, run_m(x_up, 512, -28.0))["snr_db"]
    l3 = oracle.compare_f32(y_3l, run_m(x_3l, 512, -14.0))["snr_db"]
    print(f"{lbl:30s} | {sum(snrs)/5:5.2f} | " + " ".join(f"{s:5.2f}" for s in snrs) + f" | {sd:5.2f} {rg:5.2f} {up:5.2f} {l3:5.2f}")
