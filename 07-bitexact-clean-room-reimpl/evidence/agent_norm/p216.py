import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# Build pf=5 (600-hop 64-sample boxcar, d64=0, fifo=3, ungated cdf) harness testing:
# - bin_mode: 0=round/edge, 1=floor/edge (-0.05), 2=floor/center (+0.05), 3=exact hist_p (unquantized power!)
# - dec_mode: 0=exp(-dt/tau), 1=1-dt/tau (Euler), 2=1/(1+dt/tau)
# - tau_mode: 0=R[1.25,3.35], 1=exact p209 table interp on cdf, 2=smoothstep/linear in cdf [0.55,0.78]
# - w_init: 11.71875 vs 12.0 vs 11.0 vs 10.0
# - p_m_exact: 38400-sample (exact sample-by-sample 0.800s boxcar of p_fast) vs 600-hop of 64!
c_code = c_src.replace(
    "#define DET3_BOX_DELAY  26\n#define DET3_BOX_LEN    75",
    """static int g_bin_mode = 0;
static int g_dec_mode = 0;
static int g_tau_mode = 0;
static double g_w_init = 1.0 / (4096.0 / 48000.0);
static double g_r0 = 1.25, g_r1 = 3.35;
static double g_pm_fifo[4];
static double g_pf64_ring[1024];
static int g_pf64_idx = 0;
static double g_hist_p[701];
static int g_n64 = 600;
static int g_d64 = 0;
static int g_rise_clamp = 0;"""
).replace(
    "static inline int det3_l2bin(double L) {\n    int bi = (int)llround((L + 70.0) * 10.0);",
    "static inline int det3_l2bin(double L) {\n    int bi = (g_bin_mode == 1 || g_bin_mode == 2) ? (int)floor((L + 70.0) * 10.0) : (int)llround((L + 70.0) * 10.0);"
).replace(
    "        double Lj = -70.0 + 0.1 * (double)j;\n        st->bin_p[j] = pow(10.0, (Lj + 0.691) / 10.0);",
    "        double Lj = -70.0 + 0.1 * ((double)j + (g_bin_mode == 2 ? 0.5 : 0.0));\n        st->bin_p[j] = pow(10.0, (Lj + 0.691) / 10.0);"
).replace(
    "st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = 1.0 / dt4k; /* W_init = 1.0 s / (4096/sr) = 11.71875 */",
    """memset(g_hist_p, 0, sizeof(g_hist_p));
    memset(g_pm_fifo, 0, sizeof(g_pm_fifo));
    memset(g_pf64_ring, 0, sizeof(g_pf64_ring));
    g_pf64_idx = 0;
    int bi0 = det3_l2bin(st->exp_reset_lkfs);
    st->hist_w[bi0] = g_w_init;
    g_hist_p[bi0] = g_w_init * pow(10.0, (st->exp_reset_lkfs + 0.691) / 10.0);"""
).replace(
    """    double sum_w = 0.0;
    for (int j = 0; j < DET3_BOX_LEN; j++) {
        int idx = (st->p512_idx - 1 - DET3_BOX_DELAY - j) & (DET3_RING_LEN - 1);
        sum_w += st->p512_ring[idx];
    }
    double p_m = sum_w / (double)DET3_BOX_LEN;""",
    """    double sum_w = 0.0;
    for (int j = 0; j < g_n64; j++) {
        sum_w += g_pf64_ring[(g_pf64_idx - 1 - g_d64 - j) & 1023];
    }
    double p_m_now = sum_w / (double)g_n64;
    double p_m = g_pm_fifo[0];
    g_pm_fifo[0] = g_pm_fifo[1];
    g_pm_fifo[1] = g_pm_fifo[2];
    g_pm_fifo[2] = p_m_now;"""
).replace(
    """        double Wtot = 0.0, Wle = 0.0;
        for (int j = b_min; j < DET3_HIST_BINS; j++) {
            Wtot += st->hist_w[j];
            if (j <= b_I) Wle += st->hist_w[j];
        }""",
    """        double Wtot = 0.0, Wle = 0.0;
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            Wtot += st->hist_w[j];
            if (j <= b_I) Wle += st->hist_w[j];
        }"""
).replace(
    """            if (R >= 3.25) {
                tau = 2.0;
            } else if (R > 1.25) {
                tau = 5.0 - 3.0 * (R - 1.25) / 2.0;
            }""",
    """            if (g_tau_mode == 0) {
                if (R >= g_r1) tau = 2.0;
                else if (R > g_r0) tau = 5.0 - 3.0 * (R - g_r0) / (g_r1 - g_r0);
            } else if (g_tau_mode == 1) {
                /* Linear in cdf on [0.55, 0.78] */
                if (cdf >= 0.78) tau = 2.0;
                else if (cdf > 0.55) tau = 5.0 - 3.0 * (cdf - 0.55) / (0.78 - 0.55);
            } else if (g_tau_mode == 2) {
                /* Exact piecewise table from p209 (D=6,10,16 dB) */
                static const double cx[7] = {0.54, 0.55, 0.60, 0.65, 0.70, 0.75, 0.785};
                static const double ty[7] = {5.00, 4.96, 4.69, 4.30, 3.66, 2.83, 2.00};
                if (cdf >= cx[6]) tau = 2.0;
                else if (cdf <= cx[0]) tau = 5.0;
                else {
                    for (int m=0;m<6;m++) if (cdf >= cx[m] && cdf <= cx[m+1]) {
                        tau = ty[m] + (ty[m+1]-ty[m])*(cdf-cx[m])/(cx[m+1]-cx[m]);
                        break;
                    }
                }
            }"""
).replace(
    """        double dec = exp(-dt4k / tau);
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) st->hist_w[j] *= dec;
        }
        st->hist_w[det3_l2bin(L_m)] += 1.0;

        double wg = 0.0, pg = 0.0;
        for (int j = b_min; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) {
                wg += st->hist_w[j];
                pg += st->hist_w[j] * st->bin_p[j];
            }
        }""",
    """        double dec = (g_dec_mode == 0) ? exp(-dt4k / tau) : ((g_dec_mode == 1) ? (1.0 - dt4k / tau) : (1.0 / (1.0 + dt4k / tau)));
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) { st->hist_w[j] *= dec; g_hist_p[j] *= dec; }
        }
        int bi = det3_l2bin(L_m);
        st->hist_w[bi] += 1.0;
        g_hist_p[bi] += p_m;

        double wg = 0.0, pg = 0.0;
        for (int j = b_min; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) {
                wg += st->hist_w[j];
                pg += (g_bin_mode == 3) ? g_hist_p[j] : (st->hist_w[j] * st->bin_p[j]);
            }
        }"""
).replace(
    "            memcpy(st->hist_w, new_w, sizeof(new_w));",
    """            double sc = pow(10.0, -drop / 10.0);
            double new_p[DET3_HIST_BINS]; memset(new_p, 0, sizeof(new_p));
            for (int j = 0; j < DET3_HIST_BINS; j++) if (st->hist_w[j] > 0.0) {
                int nj = j - 15; if (nj < 0) nj = 0;
                new_p[nj] += g_hist_p[j] * sc;
            }
            memcpy(st->hist_w, new_w, sizeof(new_w));
            memcpy(g_hist_p, new_p, sizeof(new_p));
            for (int j = 0; j < 3; j++) g_pm_fifo[j] *= sc;"""
).replace(
    "if ((st->sample_idx & 63ULL) == 0ULL) {\n                    if (st->p_fast > pf_hop_max) pf_hop_max = st->p_fast;\n                    hop64_cnt++;\n                }",
    "if ((st->sample_idx & 63ULL) == 0ULL) {\n                    if (st->p_fast > pf_hop_max) pf_hop_max = st->p_fast;\n                    hop64_cnt++;\n                    g_pf64_ring[g_pf64_idx & 1023] = (double)st->p_fast;\n                    g_pf64_idx++;\n                }"
) + """
void set_p216(int bmode, int dmode, int tmode, double winit, double r0, double r1, int n64, int d64) {
    g_bin_mode = bmode; g_dec_mode = dmode; g_tau_mode = tmode; g_w_init = winit;
    g_r0 = r0; g_r1 = r1; g_n64 = n64; g_d64 = d64;
}
"""
c_path = SCRATCH / "p216_test.c"
so_path = SCRATCH / "libp216_test.dylib"
c_path.write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [
    ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int
]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p216.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int]

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
data = {c: (oracle.read_f32(oracle.CAPTURES_DIR/f"{c}_v100_Poff/00_in.f32"),
            oracle.read_f32(oracle.CAPTURES_DIR/f"{c}_v100_Poff/01_Norm.f32")) for c in clips}

SR = 48000; n_seg = 120 * 4096; a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0)
x_b3 = array.array("f", [0.0]*(2*2*n_seg))
for i in range(2*n_seg):
    s = math.sin(2*math.pi*1000.0*i/SR)*(a14 if i < n_seg else a34)
    x_b3[2*i] = s; x_b3[2*i+1] = s
ref_b3 = oracle.run_box("Norm", x_b3, 2, block_size=512)

def run_cfg(label, bmode=0, dmode=0, tmode=0, winit=11.71875, r0=1.25, r1=3.35, n64=600, d64=0):
    lib.set_p216(bmode, dmode, tmode, winit, r0, r1, n64, d64)
    snrs = []; parts = []
    for clip in clips:
        xin, ref = data[clip]
        nf = len(xin)//2; out = array.array("f", [0.0])*(2*nf)
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
        lib.norm_process_interleaved(st, (ctypes.c_float*len(xin)).from_buffer(xin), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
        lib.norm_destroy(st)
        s = oracle.compare_f32(ref, out)["snr_db"]; snrs.append(s); parts.append(f"{clip[:4]}={s:5.2f}")
    nf = len(x_b3)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x_b3)).from_buffer(x_b3), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
    lib.norm_destroy(st)
    sb3 = oracle.compare_f32(ref_b3, out)["snr_db"]
    print(f"{label:28s}: mean={sum(snrs)/5:6.2f} | " + " ".join(parts) + f" | B3sd={sb3:5.2f}")

run_cfg("base (round, exp, R[1.25,3.35])")
run_cfg("bmode=1 (floor/edge -0.05)", bmode=1)
run_cfg("bmode=2 (floor/center)", bmode=2)
run_cfg("bmode=3 (exact hist_p!)", bmode=3)
run_cfg("dmode=1 (Euler 1-dt/tau)", dmode=1)
run_cfg("dmode=2 (1/(1+dt/tau))", dmode=2)
run_cfg("tmode=1 (lin cdf 0.55..0.78)", tmode=1)
run_cfg("tmode=2 (exact p209 table)", tmode=2)
run_cfg("bmode=1 + dmode=1", bmode=1, dmode=1)
run_cfg("bmode=1 + tmode=2", bmode=1, tmode=2)
run_cfg("bmode=2 + tmode=2", bmode=2, tmode=2)
run_cfg("bmode=3 + tmode=2", bmode=3, tmode=2)
for n64 in (592, 596, 600, 604, 608):
    run_cfg(f"n64={n64} d64=0", n64=n64, d64=0)
for w0 in (10.0, 11.0, 11.71875, 12.0, 12.5):
    run_cfg(f"w_init={w0:.2f}", winit=w0)
