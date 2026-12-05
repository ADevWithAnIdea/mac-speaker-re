import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# Properly wire pf_win48 (1ms) and pf_win512 (10.7ms) on pf_buf[i] AND update BOTH 512-samp and 4096-samp unlock sites!
c_mod = c_src.replace(
    "    float p_fast;",
    "    float p_fast;\n    double pf_win[512];\n    int pf_wpos;"
).replace(
    "    st->p_fast = pf_init;",
    "    st->p_fast = pf_init;\n    for (int j=0;j<512;j++) st->pf_win[j] = pf_init;\n    st->pf_wpos = 0;"
).replace(
    "                st->p_fast = pf_buf[i];",
    "                st->p_fast = pf_buf[i];\n                st->pf_win[st->pf_wpos] = (double)pf_buf[i];\n                st->pf_wpos = (st->pf_wpos + 1) & 511;"
).replace(
    "#define DET3_HIST_BINS  701 /* -70.0 .. 0.0 LKFS in 0.1 dB bins */",
    """#define DET3_HIST_BINS  701
static double g_scale = 10.01;
static double g_R0 = 1.27, g_R1 = 3.18;
static double g_ws = 0.960;
static int g_uw = 48;    /* 1=inst, 48=1ms, 128=2.7ms, 512=10.7ms */
static int g_uclp = 1;   /* 0=binary, 1=clamped */
static int my_l2bin(double L) {
    int b = 700 + (int)llround(L * g_scale);
    if (b < 0) return 0;
    if (b >= DET3_HIST_BINS) return DET3_HIST_BINS - 1;
    return b;
}
static double get_L_ref(const double *win, int wpos, double pf, int uw) {
    double pr = pf;
    if (uw > 1) {
        double s = 0.0;
        for (int j = 0; j < uw; j++) s += win[(wpos - 1 - j) & 511];
        pr = s / (double)uw;
    }
    return 10.0 * log10(pr > 1e-18 ? pr : 1e-18);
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
        double tau = 5.0;
        if (Wgt > 1e-12) {
            double R = Wlt / Wgt;
            if (R >= g_R1) tau = 2.0;
            else if (R > g_R0) tau = 5.0 - 3.0 * (R - g_R0) / (g_R1 - g_R0);
        }
        double dec = exp(-dt4k / tau);
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) st->hist_w[j] *= dec;
        }
        st->hist_w[b_m] += 1.0;"""
).replace(
    """            double L_fast = 10.0 * log10((double)st->p_fast > 1e-18 ? (double)st->p_fast : 1e-18);
            if (st->L_I > st->L_d3_track) {
                if ((L_fast - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }""",
    """            double L_ref = get_L_ref(st->pf_win, st->pf_wpos, (double)st->p_fast, g_uw);
            if (st->L_I > st->L_d3_track) {
                if (g_uclp == 0) {
                    if ((L_ref - 2.0) >= st->L_I) st->L_d3_track = st->L_I;
                } else if ((L_ref - 2.0) > st->L_d3_track) {
                    st->L_d3_track = (st->L_I < (L_ref - 2.0)) ? st->L_I : (L_ref - 2.0);
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }"""
).replace(
    """                    if (st->sample_idx > 0ULL && st->det3_k >= 5 && st->L_I > st->L_d3_track) {
                        double L_fast = 10.0 * log10((double)st->p_fast > 1e-12 ? (double)st->p_fast : 1e-12);
                        if ((L_fast - 2.0) >= st->L_I) {
                            st->L_d3_track = st->L_I;
                            st->L_det3 = st->L_d3_track;
                        }
                    }""",
    """                    if (st->sample_idx > 0ULL && st->det3_k >= 5 && st->L_I > st->L_d3_track) {
                        double L_ref = get_L_ref(st->pf_win, st->pf_wpos, (double)st->p_fast, g_uw);
                        if (g_uclp == 0) {
                            if ((L_ref - 2.0) >= st->L_I) {
                                st->L_d3_track = st->L_I;
                                st->L_det3 = st->L_d3_track;
                            }
                        } else if ((L_ref - 2.0) > st->L_d3_track) {
                            st->L_d3_track = (st->L_I < (L_ref - 2.0)) ? st->L_I : (L_ref - 2.0);
                            st->L_det3 = st->L_d3_track;
                        }
                    }"""
) + """
void set_p270(int uw, int uc, double r0, double r1, double ws) { g_uw=uw; g_uclp=uc; g_R0=r0; g_R1=r1; g_ws=ws; }
"""
c_path = SCRATCH / "p270_test.c"; so_path = SCRATCH / "libp270_test.dylib"
c_path.write_text(c_mod)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p270.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double]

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

print("=== 1. PROPERLY WIRED RIPPLE-FREE UNLOCK (BOTH 512 & 4096 SITES) ===")
print(f"{'Mode':24s} | {'mean':>5s} | {'sys':>5s} {'spc':>5s} {'mus':>5s} {'str':>5s} {'spn':>5s} | {'sd':>5s} {'rg':>5s} {'up':>5s} {'3l':>5s}")
for uw, uc, ws in [
    (1, 0, 0.960),
    (1, 1, 0.960),
    (48, 0, 0.960),
    (48, 1, 0.960),
    (48, 1, 0.966),
    (128, 1, 0.960),
    (512, 1, 0.960),
    (512, 1, 0.966),
    (48, 1, 0.975),
]:
    lib.set_p270(uw, uc, 1.27, 3.18, ws)
    snrs = [oracle.compare_f32(ref, run_m(xin, 512))["snr_db"] for _, xin, ref in loaded]
    sd = oracle.compare_f32(y_sd, run_m(x_sd, 512))["snr_db"]
    rg = oracle.compare_f32(y_rg, run_m(x_rg, 512))["snr_db"]
    up = oracle.compare_f32(y_up, run_m(x_up, 512, -28.0))["snr_db"]
    l3 = oracle.compare_f32(y_3l, run_m(x_3l, 512, -14.0))["snr_db"]
    print(f"uw={uw:3d} clp={uc} ws={ws:.3f}    | {sum(snrs)/5:5.2f} | " + " ".join(f"{s:5.2f}" for s in snrs) + f" | {sd:5.2f} {rg:5.2f} {up:5.2f} {l3:5.2f}")

print("\n=== 2. TOP ERROR BLOCKS AT uw=48 clp=1 ws=0.960 ===")
lib.set_p270(48, 1, 1.27, 3.18, 0.960)
for t, xin, ref in loaded:
    pred = run_m(xin, 512)
    nf = len(ref)//2; nk = nf // 4096
    tot_e = 0.0; ke = []
    for k in range(nk):
        i0, i1 = 2*k*4096, 2*(k+1)*4096
        e = sum((ref[i]-pred[i])**2 for i in range(i0, i1))
        tot_e += e; ke.append((e, k))
    ke.sort(reverse=True)
    top = ", ".join(f"k={k}({e/tot_e*100:.1f}%)" for e, k in ke[:7])
    print(f"  {t:16s} SNR={oracle.compare_f32(ref, pred)['snr_db']:5.2f} | {top}")
