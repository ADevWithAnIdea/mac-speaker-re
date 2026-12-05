import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

c_mod = c_src.replace(
    "#define DET3_HIST_BINS  701 /* -70.0 .. 0.0 LKFS in 0.1 dB bins */",
    """#define DET3_HIST_BINS  701
static int g_box = 600;
static int g_umode = 0; /* 0:inst@%512==0, 1:max64@%512==0, 2:inst@%512==511, 3:max_all@%512==511, 4:max64_per_chunk */
static double g_uoff = 2.0;
static double g_ws = 0.960;
static double g_R0 = 1.27, g_R1 = 3.18;
static int my_l2bin(double L) {
    int b = 700 + (int)llround(L * 10.01);
    if (b < 0) return 0;
    if (b >= DET3_HIST_BINS) return DET3_HIST_BINS - 1;
    return b;
}"""
).replace(
    "    float p_fast;",
    "    float p_fast;\n    double pf_512_max;"
).replace(
    "    st->p_fast = pf_init;",
    "    st->p_fast = pf_init;\n    st->pf_512_max = pf_init;"
).replace(
    "    st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = 1.0 / dt4k; /* W_init = 1.0 s / (4096/sr) = 11.71875 */",
    "    st->hist_w[my_l2bin(st->exp_reset_lkfs)] = (1.0 / dt4k) * g_ws;"
).replace(
    """    double sum_w = 0.0;
    for (int j = 0; j < DET3_BOX64_LEN; j++) {
        int idx = (st->pf64_idx - 1 - j) & (DET3_PF64_RING - 1);
        sum_w += st->pf64_ring[idx];
    }
    double p_m_now = sum_w / (double)DET3_BOX64_LEN;""",
    """    double sum_w = 0.0;
    for (int j = 0; j < g_box; j++) {
        int idx = (st->pf64_idx - 1 - j) & (DET3_PF64_RING - 1);
        sum_w += st->pf64_ring[idx];
    }
    double p_m_now = sum_w / (double)g_box;"""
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
    """            double pr = (g_umode == 1 || g_umode == 3) ? st->pf_512_max : (double)st->p_fast;
            double L_fast = 10.0 * log10(pr > 1e-18 ? pr : 1e-18);
            if (st->L_I > st->L_d3_track) {
                if ((L_fast - g_uoff) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }"""
).replace(
    "                st->p_fast = pf_buf[i];",
    "                st->p_fast = pf_buf[i];\n                if ((double)pf_buf[i] > st->pf_512_max) st->pf_512_max = (double)pf_buf[i];"
).replace(
    """                    if (st->sample_idx > 0ULL && st->det3_k >= 5 && st->L_I > st->L_d3_track) {
                        double L_fast = 10.0 * log10((double)st->p_fast > 1e-12 ? (double)st->p_fast : 1e-12);
                        if ((L_fast - 2.0) >= st->L_I) {
                            st->L_d3_track = st->L_I;
                            st->L_det3 = st->L_d3_track;
                        }
                    }""",
    """                    if (g_umode < 2 && st->sample_idx > 0ULL && st->det3_k >= 5 && st->L_I > st->L_d3_track) {
                        double pr = (g_umode == 1) ? st->pf_512_max : (double)st->p_fast;
                        double L_fast = 10.0 * log10(pr > 1e-12 ? pr : 1e-12);
                        if ((L_fast - g_uoff) >= st->L_I) {
                            st->L_d3_track = st->L_I;
                            st->L_det3 = st->L_d3_track;
                        }
                    }
                    if (g_umode < 2) st->pf_512_max = 0.0;"""
).replace(
    "                    step_512_end(st);",
    """                    if (g_umode >= 2 && st->det3_k >= 5 && st->L_I > st->L_d3_track) {
                        double pr = (g_umode == 3) ? st->pf_512_max : (double)st->p_fast;
                        double L_fast = 10.0 * log10(pr > 1e-12 ? pr : 1e-12);
                        if ((L_fast - g_uoff) >= st->L_I) {
                            st->L_d3_track = st->L_I;
                            st->L_det3 = st->L_d3_track;
                        }
                    }
                    if (g_umode >= 2) st->pf_512_max = 0.0;
                    step_512_end(st);"""
) + """
void set_p272(int box, int um, double uo, double ws) { g_box=box; g_umode=um; g_uoff=uo; g_ws=ws; }
"""
c_path = SCRATCH / "p272_test.c"; so_path = SCRATCH / "libp272_test.dylib"
c_path.write_text(c_mod)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p272.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]

def run_m(x, bs=512, p28=-18.0):
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, bs)
    lib.norm_destroy(st)
    return out

tracks = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
loaded = [(t, oracle.read_f32(oracle.CAPTURES_DIR/f"{t}_v100_Poff/00_in.f32"),
              oracle.read_f32(oracle.CAPTURES_DIR/f"{t}_v100_Poff/01_Norm.f32")) for t in tracks]

print("=== 1. SWEEP BOXCAR LENGTH (480..620 hops of 64) ===")
for box in (480, 512, 540, 560, 576, 588, 594, 600, 608, 616):
    lib.set_p272(box, 0, 2.0, 0.960)
    snrs = [oracle.compare_f32(ref, run_m(xin, 512))["snr_db"] for _, xin, ref in loaded]
    print(f"  box={box:3d} ({box*64/48000:.4f}s) | mean={sum(snrs)/5:5.2f} | " + " ".join(f"{s:5.2f}" for s in snrs))

print("\n=== 2. SWEEP UNLOCK MODE & OFFSET (box=600, ws=0.960) ===")
for um, uo, lbl in [
    (0, 2.0, "0:inst@0  -2.0"),
    (1, 2.0, "1:max@0   -2.0"),
    (2, 2.0, "2:inst@511 -2.0"),
    (3, 2.0, "3:max@511 -2.0"),
    (0, 1.9, "0:inst@0  -1.9"),
    (0, 2.1, "0:inst@0  -2.1"),
    (3, 2.05,"3:max@511 -2.05"),
    (1, 2.05,"1:max@0   -2.05"),
]:
    lib.set_p272(600, um, uo, 0.960)
    snrs = [oracle.compare_f32(ref, run_m(xin, 512))["snr_db"] for _, xin, ref in loaded]
    print(f"  {lbl:18s} | mean={sum(snrs)/5:5.2f} | " + " ".join(f"{s:5.2f}" for s in snrs))
