import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# Instrument stage01_norm.c with switches for:
# - g_rise_clamp: 0=old binary, 1=clamp fmin(L_I, L_fast-2.0)
# - g_R0, g_R1: R bounds
# - g_cdf_mode: 0=ungated b_I pre, 1=gated b_I pre, 2=ungated b_I post-push(no dec on new), 3=gated post-push, 4=ungated b_I_prev(1-step delayed tau), 5=ungated b_d3_track
# - g_sym_R: 0=asymmetric (only cdf), 1=tau only adapts when L_m < L_I, 2=different R on rise
# - g_tau_floor_up: tau clamp on rise (if >0)
c_mod = c_src.replace(
    "#define DET3_HIST_BINS  701 /* -70.0 .. 0.0 LKFS in 0.1 dB bins */",
    """#define DET3_HIST_BINS  701
static int g_rise_clamp = 0;
static int g_cdf_mode = 0;
static double g_R0 = 1.25, g_R1 = 3.35;
static double g_prev_tau = 5.0;"""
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
        int b_I = (g_cdf_mode == 5) ? det3_l2bin(st->L_d3_track) : det3_l2bin(st->L_I);
        double tau = 5.0;
        if (g_cdf_mode == 4) {
            tau = g_prev_tau;
        } else {
            int j0 = (g_cdf_mode == 1 || g_cdf_mode == 3) ? b_min : 0;
            double Wtot = 0.0, Wle = 0.0;
            for (int j = j0; j < DET3_HIST_BINS; j++) {
                Wtot += st->hist_w[j];
                if (j <= b_I) Wle += st->hist_w[j];
            }
            if (g_cdf_mode == 2 || g_cdf_mode == 3) {
                if (b_m >= j0) {
                    Wtot += 1.0;
                    if (b_m <= b_I) Wle += 1.0;
                }
            }
            double cdf = (Wtot > 1e-12) ? (Wle / Wtot) : 0.0;
            if (cdf >= 0.9999) {
                tau = 2.0;
            } else {
                double R = cdf / (1.0 - cdf);
                if (R >= g_R1) tau = 2.0;
                else if (R > g_R0) tau = 5.0 - 3.0 * (R - g_R0) / (g_R1 - g_R0);
            }
            if (g_cdf_mode == 6 && L_m > st->L_I) tau = 5.0;
        }
        double dec = exp(-dt4k / tau);
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) st->hist_w[j] *= dec;
        }
        st->hist_w[b_m] += 1.0;"""
).replace(
    """        if (wg > 1e-9) {
            st->L_I = 10.0 * log10((pg / wg) > 1e-18 ? (pg / wg) : 1e-18) - 0.691;
            double L_fast = 10.0 * log10((double)st->p_fast > 1e-18 ? (double)st->p_fast : 1e-18);
            if (st->L_I <= st->L_d3_track) {
                st->L_d3_track = st->L_I;
            } else if (L_fast - 2.0 >= st->L_I) {
                st->L_d3_track = st->L_I;
            }""",
    """        if (wg > 1e-9) {
            st->L_I = 10.0 * log10((pg / wg) > 1e-18 ? (pg / wg) : 1e-18) - 0.691;
            if (g_cdf_mode == 4) {
                int bIn = det3_l2bin(st->L_I);
                double Wt2 = 0.0, Wl2 = 0.0;
                for (int j = 0; j < DET3_HIST_BINS; j++) {
                    Wt2 += st->hist_w[j];
                    if (j <= bIn) Wl2 += st->hist_w[j];
                }
                double c2 = (Wt2 > 1e-12) ? (Wl2 / Wt2) : 0.0;
                double t2 = 5.0;
                if (c2 >= 0.9999) t2 = 2.0;
                else {
                    double R2 = c2 / (1.0 - c2);
                    if (R2 >= g_R1) t2 = 2.0;
                    else if (R2 > g_R0) t2 = 5.0 - 3.0 * (R2 - g_R0) / (g_R1 - g_R0);
                }
                g_prev_tau = t2;
            }
            double L_fast = 10.0 * log10((double)st->p_fast > 1e-18 ? (double)st->p_fast : 1e-18);
            if (st->L_I <= st->L_d3_track) {
                st->L_d3_track = st->L_I;
            } else if (g_rise_clamp == 0) {
                if (L_fast - 2.0 >= st->L_I) st->L_d3_track = st->L_I;
            } else {
                if (L_fast - 2.0 > st->L_d3_track) {
                    st->L_d3_track = (st->L_I < L_fast - 2.0) ? st->L_I : (L_fast - 2.0);
                }
            }"""
) + """
void set_p239(int rc, int cm, double r0, double r1) { g_rise_clamp=rc; g_cdf_mode=cm; g_R0=r0; g_R1=r1; }
"""
c_path = SCRATCH / "p239_test.c"
so_path = SCRATCH / "libp239_test.dylib"
c_path.write_text(c_mod)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p239.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]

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
a28 = 10.0**(-28.0/20.0); a22 = 10.0**(-22.0/20.0)
x_sd = array.array("f", [0.0]*(2*2*n_seg))
x_rg = array.array("f", [0.0]*(2*2*n_seg))
x_up = array.array("f", [0.0]*(2*2*n_seg))
for i in range(2*n_seg):
    s = math.sin(2.0*math.pi*1000.0*i/SR)
    x_sd[2*i] = x_sd[2*i+1] = s * (a14 if i < n_seg else a34)
    x_rg[2*i] = x_rg[2*i+1] = s * (a14 if i < n_seg else a54)
    x_up[2*i] = x_up[2*i+1] = s * (a28 if i < n_seg else a22)
y_sd = oracle.run_box("Norm", x_sd, 2, block_size=512)
y_rg = oracle.run_box("Norm", x_rg, 2, block_size=512)
y_up = oracle.run_box("Norm", x_up, 2, block_size=512, overrides=[("Norm", 28, -28.0)])

configs = [
    ("BASE old(rc=0,cm=0,1.25-3.35)", 0, 0, 1.25, 3.35),
    ("rc=1, cm=0, 1.25-3.35",         1, 0, 1.25, 3.35),
    ("rc=1, cm=0, 1.27-3.18",         1, 0, 1.27, 3.18),
    ("rc=1, cm=1(gated), 1.27-3.18",  1, 1, 1.27, 3.18),
    ("rc=1, cm=2(post), 1.27-3.18",   1, 2, 1.27, 3.18),
    ("rc=1, cm=3(gpost), 1.27-3.18",  1, 3, 1.27, 3.18),
    ("rc=1, cm=4(1step), 1.27-3.18",  1, 4, 1.27, 3.18),
    ("rc=1, cm=5(d3trk), 1.27-3.18",  1, 5, 1.27, 3.18),
    ("rc=1, cm=6(up=5s), 1.27-3.18",  1, 6, 1.27, 3.18),
    ("rc=1, cm=1(gated), 1.25-3.35",  1, 1, 1.25, 3.35),
    ("rc=1, cm=2(post), 1.25-3.35",   1, 2, 1.25, 3.35),
    ("rc=1, cm=4(1step), 1.25-3.35",  1, 4, 1.25, 3.35),
]
print(f"{'Config':30s} | {'mean':>5s} | {'sys':>5s} {'spc':>5s} {'mus':>5s} {'str':>5s} {'spn':>5s} | {'sd':>5s} {'rg':>5s} {'up':>5s}")
for lbl, rc, cm, r0, r1 in configs:
    lib.set_p239(rc, cm, r0, r1)
    snrs = [oracle.compare_f32(ref, run_m(xin, 512))["snr_db"] for _, xin, ref in loaded]
    sd = oracle.compare_f32(y_sd, run_m(x_sd, 512))["snr_db"]
    rg = oracle.compare_f32(y_rg, run_m(x_rg, 512))["snr_db"]
    up = oracle.compare_f32(y_up, run_m(x_up, 512, -28.0))["snr_db"]
    print(f"{lbl:30s} | {sum(snrs)/5:5.2f} | " + " ".join(f"{s:5.2f}" for s in snrs) + f" | {sd:5.2f} {rg:5.2f} {up:5.2f}")
