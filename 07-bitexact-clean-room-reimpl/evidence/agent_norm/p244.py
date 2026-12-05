import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

c_mod = c_src.replace(
    "#define DET3_HIST_BINS  701 /* -70.0 .. 0.0 LKFS in 0.1 dB bins */",
    """#define DET3_HIST_BINS  701
static int g_mode = 0;
/* 0: old Wle/Wgt (Wgt==0 -> 2.0)
 * 1: Wle/Wgt (Wgt==0 -> 5.0)
 * 2: Wlt/Wgt (skip b_I! Wgt==0 -> 5.0)
 * 3: Wlt/Wge (j < b_I vs j >= b_I)
 * 4: (Wlt + 0.5*Wbi) / (Wgt + 0.5*Wbi)
 * 5: post Wlt/Wgt (include b_m before decay)
 * 6: post Wlt/Wge
 * 7: post (Wlt + 0.5*Wbi) / (Wgt + 0.5*Wbi)
 */
static double g_R0 = 1.27, g_R1 = 3.18;"""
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
        double Wlt = 0.0, Wgt = 0.0, Wbi = st->hist_w[b_I];
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (j < b_I) Wlt += st->hist_w[j];
            else if (j > b_I) Wgt += st->hist_w[j];
        }
        if (g_mode >= 5) {
            if (b_m < b_I) Wlt += 1.0;
            else if (b_m > b_I) Wgt += 1.0;
            else Wbi += 1.0;
        }
        double num = 0.0, den = 0.0;
        int m = (g_mode >= 5) ? (g_mode - 3) : g_mode;
        if (m == 0 || m == 1) { num = Wlt + Wbi; den = Wgt; }
        else if (m == 2) { num = Wlt; den = Wgt; }
        else if (m == 3) { num = Wlt; den = Wgt + Wbi; }
        else if (m == 4) { num = Wlt + 0.5 * Wbi; den = Wgt + 0.5 * Wbi; }
        double tau = 5.0;
        if (den <= 1e-12) {
            tau = (g_mode == 0 && num > 1e-12) ? 2.0 : 5.0;
        } else {
            double R = num / den;
            if (R >= g_R1) tau = 2.0;
            else if (R > g_R0) tau = 5.0 - 3.0 * (R - g_R0) / (g_R1 - g_R0);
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
void set_p244(int mode, double r0, double r1) { g_mode = mode; g_R0 = r0; g_R1 = r1; }
"""
c_path = SCRATCH / "p244_test.c"
so_path = SCRATCH / "libp244_test.dylib"
c_path.write_text(c_mod)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p244.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_double]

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

# Also 3-level
a20 = 10.0**(-20.0/20.0); a30 = 10.0**(-30.0/20.0)
x_3l = array.array("f", [0.0]*(2*240*4096))
for i in range(240*4096):
    k = i // 4096; amp = a14 if k < 96 else (a20 if k < 144 else a30)
    s = math.sin(2.0*math.pi*1000.0*i/SR)*amp
    x_3l[2*i] = x_3l[2*i+1] = s
y_3l = oracle.run_box("Norm", x_3l, 2, block_size=512, overrides=[("Norm", 28, -14.0)])

print(f"{'Mode & R':28s} | {'mean':>5s} | {'sys':>5s} {'spc':>5s} {'mus':>5s} {'str':>5s} {'spn':>5s} | {'sd':>5s} {'rg':>5s} {'up':>5s} {'3l':>5s}")
tests = [
    ("0:old Wle/Wgt [1.25,3.35]", 0, 1.25, 3.35),
    ("1:Wle/Wgt(0->5) [1.27,3.18]", 1, 1.27, 3.18),
    ("2:Wlt/Wgt(skip) [1.27,3.18]", 2, 1.27, 3.18),
    ("2:Wlt/Wgt(skip) [1.25,3.25]", 2, 1.25, 3.25),
    ("2:Wlt/Wgt(skip) [1.25,3.35]", 2, 1.25, 3.35),
    ("3:Wlt/Wge       [1.27,3.18]", 3, 1.27, 3.18),
    ("3:Wlt/Wge       [1.25,3.25]", 3, 1.25, 3.25),
    ("3:Wlt/Wge       [1.25,3.35]", 3, 1.25, 3.35),
    ("4:half          [1.27,3.18]", 4, 1.27, 3.18),
    ("4:half          [1.25,3.30]", 4, 1.25, 3.30),
    ("5:post Wlt/Wgt  [1.27,3.18]", 5, 1.27, 3.18),
    ("5:post Wlt/Wgt  [1.25,3.30]", 5, 1.25, 3.30),
    ("6:post Wlt/Wge  [1.27,3.18]", 6, 1.27, 3.18),
    ("6:post Wlt/Wge  [1.25,3.30]", 6, 1.25, 3.30),
    ("7:post half     [1.27,3.18]", 7, 1.27, 3.18),
    ("7:post half     [1.25,3.30]", 7, 1.25, 3.30),
]
for lbl, m, r0, r1 in tests:
    lib.set_p244(m, r0, r1)
    snrs = [oracle.compare_f32(ref, run_m(xin, 512))["snr_db"] for _, xin, ref in loaded]
    sd = oracle.compare_f32(y_sd, run_m(x_sd, 512))["snr_db"]
    rg = oracle.compare_f32(y_rg, run_m(x_rg, 512))["snr_db"]
    up = oracle.compare_f32(y_up, run_m(x_up, 512, -28.0))["snr_db"]
    l3 = oracle.compare_f32(y_3l, run_m(x_3l, 512, -14.0))["snr_db"]
    print(f"{lbl:28s} | {sum(snrs)/5:5.2f} | " + " ".join(f"{s:5.2f}" for s in snrs) + f" | {sd:5.2f} {rg:5.2f} {up:5.2f} {l3:5.2f}")
