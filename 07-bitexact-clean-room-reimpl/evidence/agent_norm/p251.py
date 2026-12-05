import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# Test 1: Replace discrete bin_p with continuous hist_p[701] AND continuous ring buffer (N=512)!
c_mod = c_src.replace(
    "    double hist_w[DET3_HIST_BINS];\n    double bin_p[DET3_HIST_BINS];",
    """    double hist_w[DET3_HIST_BINS];
    double hist_p[DET3_HIST_BINS];
    double bin_p[DET3_HIST_BINS];
    double rb_p[512];
    double rb_L[512];
    double rb_w[512];
    int rb_cnt;"""
).replace(
    "#define DET3_HIST_BINS  701 /* -70.0 .. 0.0 LKFS in 0.1 dB bins */",
    """#define DET3_HIST_BINS  701
static int g_hmode = 0;
/* 0: old discrete bin_p
 * 1: continuous hist_p[701] (0.1 dB bins for cdf & gate, exact p_m in hist_p)
 * 2: continuous ring buffer (exact L_i <= L_I for cdf, exact L_i >= Lg-20 for gate, exact p_m)
 * 3: continuous ring buffer with Wgt==0 -> 5.0
 * 4: continuous hist_p[701] with Wgt==0 -> 5.0
 * 5: continuous hist_p[701] with Wlt/Wgt (skip b_I)
 * 6: continuous ring buffer with strict L_i < L_I vs L_i > L_I
 */
static double g_R0 = 1.25, g_R1 = 3.35;
static int g_tshape = 0; /* 0: R_lin, 1: R_pow(1.0, 3.15, 1.3), 2: cdf_pow(0.45, 0.76, 2.7) */"""
).replace(
    "    st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = 1.0 / dt4k; /* W_init = 1.0 s / (4096/sr) = 11.71875 */",
    """    memset(st->hist_p, 0, sizeof(st->hist_p));
    double w0 = 1.0 / dt4k;
    double p0 = pow(10.0, (st->exp_reset_lkfs + 0.691) / 10.0);
    int b0 = det3_l2bin(st->exp_reset_lkfs);
    st->hist_w[b0] = w0;
    st->hist_p[b0] = w0 * p0;
    st->rb_w[0] = w0; st->rb_p[0] = p0; st->rb_L[0] = st->exp_reset_lkfs; st->rb_cnt = 1;"""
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
        st->hist_w[det3_l2bin(L_m)] += 1.0;

        double wg = 0.0, pg = 0.0;
        for (int j = b_min; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) {
                wg += st->hist_w[j];
                pg += st->hist_w[j] * st->bin_p[j];
            }
        }""",
    """        double L_min_gate = L_gate_ref - 20.0;
        int b_min = det3_l2bin(L_min_gate);
        int b_m = det3_l2bin(L_m);
        int b_I = det3_l2bin(st->L_I);
        double Wlt = 0.0, Wgt = 0.0, Wbi = 0.0;
        if (g_hmode == 2 || g_hmode == 3 || g_hmode == 6) {
            for (int j = 0; j < st->rb_cnt; j++) {
                if (st->rb_L[j] < st->L_I - 1e-12) Wlt += st->rb_w[j];
                else if (st->rb_L[j] > st->L_I + 1e-12) Wgt += st->rb_w[j];
                else Wbi += st->rb_w[j];
            }
        } else {
            for (int j = 0; j < DET3_HIST_BINS; j++) {
                if (j < b_I) Wlt += st->hist_w[j];
                else if (j > b_I) Wgt += st->hist_w[j];
                else Wbi += st->hist_w[j];
            }
        }
        double num = (g_hmode == 5 || g_hmode == 6) ? Wlt : (Wlt + Wbi);
        double den = Wgt;
        double tau = 5.0;
        if (den <= 1e-12) {
            tau = ((g_hmode == 0 || g_hmode == 1 || g_hmode == 2) && num > 1e-12) ? 2.0 : 5.0;
        } else {
            double R = num / den;
            double cdf = num / (num + den);
            if (g_tshape == 0) {
                if (R >= g_R1) tau = 2.0;
                else if (R > g_R0) tau = 5.0 - 3.0 * (R - g_R0) / (g_R1 - g_R0);
            } else if (g_tshape == 1) {
                if (R >= g_R1) tau = 2.0;
                else if (R > g_R0) tau = 5.0 - 3.0 * pow((R - g_R0) / (g_R1 - g_R0), 1.30);
            } else {
                if (cdf >= 0.76) tau = 2.0;
                else if (cdf > 0.45) tau = 5.0 - 3.0 * pow((cdf - 0.45) / (0.76 - 0.45), 2.70);
            }
        }
        double dec = exp(-dt4k / tau);
        if (g_hmode == 2 || g_hmode == 3 || g_hmode == 6) {
            for (int j = 0; j < st->rb_cnt; j++) st->rb_w[j] *= dec;
            if (st->rb_cnt < 512) {
                st->rb_w[st->rb_cnt] = 1.0; st->rb_p[st->rb_cnt] = p_m; st->rb_L[st->rb_cnt] = L_m;
                st->rb_cnt++;
            } else {
                memmove(st->rb_w, st->rb_w+1, 511*sizeof(double));
                memmove(st->rb_p, st->rb_p+1, 511*sizeof(double));
                memmove(st->rb_L, st->rb_L+1, 511*sizeof(double));
                st->rb_w[511] = 1.0; st->rb_p[511] = p_m; st->rb_L[511] = L_m;
            }
        } else {
            for (int j = 0; j < DET3_HIST_BINS; j++) {
                if (st->hist_w[j] > 0.0) { st->hist_w[j] *= dec; st->hist_p[j] *= dec; }
            }
            st->hist_w[b_m] += 1.0;
            st->hist_p[b_m] += p_m;
        }

        double wg = 0.0, pg = 0.0;
        if (g_hmode == 2 || g_hmode == 3 || g_hmode == 6) {
            for (int j = 0; j < st->rb_cnt; j++) {
                if (st->rb_L[j] >= L_min_gate) {
                    wg += st->rb_w[j];
                    pg += st->rb_w[j] * st->rb_p[j];
                }
            }
        } else if (g_hmode == 0) {
            for (int j = b_min; j < DET3_HIST_BINS; j++) {
                if (st->hist_w[j] > 0.0) { wg += st->hist_w[j]; pg += st->hist_w[j] * st->bin_p[j]; }
            }
        } else {
            for (int j = b_min; j < DET3_HIST_BINS; j++) {
                if (st->hist_w[j] > 0.0) { wg += st->hist_w[j]; pg += st->hist_p[j]; }
            }
        }"""
).replace(
    """            double new_w[DET3_HIST_BINS];
            memset(new_w, 0, sizeof(new_w));
            for (int j = 0; j < DET3_HIST_BINS; j++) {
                if (st->hist_w[j] > 0.0) {
                    int nj = j - 15; /* 1.5 dB / 0.1 dB per bin */
                    if (nj < 0) nj = 0;
                    new_w[nj] += st->hist_w[j];
                }
            }
            memcpy(st->hist_w, new_w, sizeof(new_w));
            double sc = pow(10.0, -drop / 10.0);""",
    """            double sc = pow(10.0, -drop / 10.0);
            double new_w[DET3_HIST_BINS], new_p[DET3_HIST_BINS];
            memset(new_w, 0, sizeof(new_w)); memset(new_p, 0, sizeof(new_p));
            for (int j = 0; j < DET3_HIST_BINS; j++) {
                if (st->hist_w[j] > 0.0) {
                    int nj = j - 15;
                    if (nj < 0) nj = 0;
                    new_w[nj] += st->hist_w[j];
                    new_p[nj] += st->hist_p[j] * sc;
                }
            }
            memcpy(st->hist_w, new_w, sizeof(new_w));
            memcpy(st->hist_p, new_p, sizeof(new_p));
            for (int j = 0; j < st->rb_cnt; j++) { st->rb_L[j] -= drop; st->rb_p[j] *= sc; }"""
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
void set_p251(int hm, int ts, double r0, double r1) { g_hmode=hm; g_tshape=ts; g_R0=r0; g_R1=r1; }
"""
c_path = SCRATCH / "p251_test.c"; so_path = SCRATCH / "libp251_test.dylib"
c_path.write_text(c_mod)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p251.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]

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
    ("0:old disc R[1.25,3.35]",       0, 0, 1.25, 3.35),
    ("1:hist_p   R[1.25,3.35]",       1, 0, 1.25, 3.35),
    ("1:hist_p   R[1.27,3.18]",       1, 0, 1.27, 3.18),
    ("2:ringbuf  R[1.25,3.35]",       2, 0, 1.25, 3.35),
    ("2:ringbuf  R[1.27,3.18]",       2, 0, 1.27, 3.18),
    ("3:rb(0->5) R[1.27,3.18]",       3, 0, 1.27, 3.18),
    ("4:hp(0->5) R[1.27,3.18]",       4, 0, 1.27, 3.18),
    ("5:hp(skip) R[1.27,3.18]",       5, 0, 1.27, 3.18),
    ("6:rb(skip) R[1.27,3.18]",       6, 0, 1.27, 3.18),
    ("2:ringbuf  Rpow[1.01,3.12]",    2, 1, 1.01, 3.12),
    ("2:ringbuf  cdfpow[.45,.76]",    2, 2, 1.00, 3.00),
    ("6:rb(skip) Rpow[1.01,3.12]",    6, 1, 1.01, 3.12),
    ("6:rb(skip) cdfpow[.45,.76]",    6, 2, 1.00, 3.00),
]
print(f"{'Mode':28s} | {'mean':>5s} | {'sys':>5s} {'spc':>5s} {'mus':>5s} {'str':>5s} {'spn':>5s} | {'sd':>5s} {'rg':>5s} {'up':>5s} {'3l':>5s}")
for lbl, hm, ts, r0, r1 in tests:
    lib.set_p251(hm, ts, r0, r1)
    snrs = [oracle.compare_f32(ref, run_m(xin, 512))["snr_db"] for _, xin, ref in loaded]
    sd = oracle.compare_f32(y_sd, run_m(x_sd, 512))["snr_db"]
    rg = oracle.compare_f32(y_rg, run_m(x_rg, 512))["snr_db"]
    up = oracle.compare_f32(y_up, run_m(x_up, 512, -28.0))["snr_db"]
    l3 = oracle.compare_f32(y_3l, run_m(x_3l, 512, -14.0))["snr_db"]
    print(f"{lbl:28s} | {sum(snrs)/5:5.2f} | " + " ".join(f"{s:5.2f}" for s in snrs) + f" | {sd:5.2f} {rg:5.2f} {up:5.2f} {l3:5.2f}")
