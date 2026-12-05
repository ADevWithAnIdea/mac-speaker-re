import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# Test fifo=3, bd=0, bl=74/75/76 with:
#   pf_mode 1: p_fast sampled at i%512==0 (pushed at i%512==0, BEFORE step_4096 or AFTER step_4096!)
#   pf_mode 2: mean(p_fast) over 512 samples
#   pf_mode 3: p_fast sampled at i%512==511
#   pf_mode 4: p_fast sampled at i%512==0 pushed AFTER step_4096 (so step_4096 sees previous 75 blocks)
#   pf_mode 5: 38400-sample (0.800s) exact sample-by-sample boxcar of p_fast (or 600 hops of 64!)
c_mod = c_src.replace(
    "#define DET3_BOX_DELAY  26\n#define DET3_BOX_LEN    75",
    """static int g_fifo_len = 3;
static int g_box_d = 0;
static int g_box_l = 75;
static int g_pf_mode = 1;
static double g_r0 = 1.25;
static double g_r1 = 3.35;
static double g_pm_fifo[8];
static double g_pf0 = 0.0;
static double g_pf64_ring[1024];
static int g_pf64_idx = 0;"""
).replace(
    "st->L_det3 = st->exp_reset_lkfs;",
    "st->L_det3 = st->exp_reset_lkfs;\n    memset(g_pm_fifo, 0, sizeof(g_pm_fifo));\n    memset(g_pf64_ring, 0, sizeof(g_pf64_ring));\n    g_pf64_idx = 0;"
).replace(
    """    double sum_w = 0.0;
    for (int j = 0; j < DET3_BOX_LEN; j++) {
        int idx = (st->p512_idx - 1 - DET3_BOX_DELAY - j) & (DET3_RING_LEN - 1);
        sum_w += st->p512_ring[idx];
    }
    double p_m = sum_w / (double)DET3_BOX_LEN;""",
    """    double p_m_now = 0.0;
    if (g_pf_mode == 5) {
        int n64 = g_box_l * 8;
        int d64 = g_box_d;
        for (int j = 0; j < n64; j++) p_m_now += g_pf64_ring[(g_pf64_idx - 1 - d64 - j) & 1023];
        p_m_now /= (double)n64;
    } else {
        for (int j = 0; j < g_box_l; j++) {
            int idx = (st->p512_idx - 1 - g_box_d - j) & (DET3_RING_LEN - 1);
            p_m_now += st->p512_ring[idx];
        }
        p_m_now /= (double)g_box_l;
    }
    double p_m = g_pm_fifo[0];
    for (int j = 0; j < g_fifo_len - 1; j++) g_pm_fifo[j] = g_pm_fifo[j + 1];
    g_pm_fifo[g_fifo_len - 1] = p_m_now;"""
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
    """            if (R >= g_r1) {
                tau = 2.0;
            } else if (R > g_r0) {
                tau = 5.0 - 3.0 * (R - g_r0) / (g_r1 - g_r0);
            }"""
).replace(
    "            memcpy(st->hist_w, new_w, sizeof(new_w));",
    """            memcpy(st->hist_w, new_w, sizeof(new_w));
            double sc = pow(10.0, -drop / 10.0);
            for (int j = 0; j < g_fifo_len; j++) g_pm_fifo[j] *= sc;"""
).replace(
    "if ((st->sample_idx & 63ULL) == 0ULL) {\n                    if (st->p_fast > pf_hop_max) pf_hop_max = st->p_fast;\n                    hop64_cnt++;\n                }",
    "if ((st->sample_idx & 63ULL) == 0ULL) {\n                    if (st->p_fast > pf_hop_max) pf_hop_max = st->p_fast;\n                    hop64_cnt++;\n                    g_pf64_ring[g_pf64_idx & 1023] = (double)st->p_fast;\n                    g_pf64_idx++;\n                }"
).replace(
    "step_b2_512(st, (double)st->p_fast);",
    "g_pf0 = (double)st->p_fast;\n                    step_b2_512(st, (double)st->p_fast);"
).replace(
    "                st->acc512_sum += p;\n                st->acc512_cnt++;\n                if (st->acc512_cnt == 512) {\n                    step_512_end(st, st->acc512_sum / 512.0);",
    "                st->acc512_sum += (double)st->p_fast;\n                st->acc512_cnt++;\n                if (st->acc512_cnt == 512) {\n                    double v512 = (g_pf_mode == 1) ? g_pf0 : ((g_pf_mode == 2) ? (st->acc512_sum / 512.0) : (double)st->p_fast);\n                    step_512_end(st, v512);"
) + """
void set_p214(int flen, int bd, int bl, int pfmode, double r0, double r1) {
    g_fifo_len = flen; g_box_d = bd; g_box_l = bl; g_pf_mode = pfmode; g_r0 = r0; g_r1 = r1;
}
"""
c_path = SCRATCH / "p214_test.c"
so_path = SCRATCH / "libp214_test.dylib"
c_path.write_text(c_mod)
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
lib.set_p214.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
data = {c: (oracle.read_f32(oracle.CAPTURES_DIR/f"{c}_v100_Poff/00_in.f32"),
            oracle.read_f32(oracle.CAPTURES_DIR/f"{c}_v100_Poff/01_Norm.f32")) for c in clips}

SR = 48000
n_seg = 120 * 4096; a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0)
x_b3 = array.array("f", [0.0]*(2*2*n_seg))
for i in range(2*n_seg):
    s = math.sin(2*math.pi*1000.0*i/SR)*(a14 if i < n_seg else a34)
    x_b3[2*i] = s; x_b3[2*i+1] = s
ref_b3 = oracle.run_box("Norm", x_b3, 2, block_size=512)

def run_cfg(label, flen=3, bd=0, bl=75, pfmode=1, r0=1.25, r1=3.35):
    lib.set_p214(flen, bd, bl, pfmode, r0, r1)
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

for pfmode in (1, 2, 3):
    for bd in (0, 1):
        for bl in (74, 75, 76):
            run_cfg(f"pf={pfmode} bd={bd} bl={bl}", bd=bd, bl=bl, pfmode=pfmode)
for d64 in (0, 2, 4, 6, 8):
    run_cfg(f"pf=5(64hop) d64={d64} bl=75", bd=d64, bl=75, pfmode=5)
