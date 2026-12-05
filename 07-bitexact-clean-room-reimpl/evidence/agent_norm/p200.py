import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")

c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# Parameterize Branch 3 constants in a scratch test harness so we can sweep cleanly
c_harness = c_src.replace(
    "#define DET3_BOX_DELAY  26\n#define DET3_BOX_LEN    75",
    "static int g_box_delay = 26;\nstatic int g_box_len = 75;\nstatic int g_push_k = 4;\nstatic int g_out_k = 5;\nstatic double g_r0 = 1.25;\nstatic double g_r1 = 3.25;\nstatic int g_rise_mode = 0;\nstatic int g_win_mode = 0;\nstatic double g_w_init = 1.0 / (4096.0 / 48000.0);\nstatic int g_bin_center = 0;\nstatic double g_rel_gate = 20.0;"
).replace(
    "st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = 1.0 / dt4k; /* W_init = 1.0 s / (4096/sr) = 11.71875 */",
    "st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = g_w_init;"
).replace(
    "        double Lj = -70.0 + 0.1 * (double)j;",
    "        double Lj = -70.0 + 0.1 * ((double)j + (g_bin_center ? 0.5 : 0.0));"
).replace(
    "    int bi = (int)llround((L + 70.0) * 10.0);",
    "    int bi = g_bin_center ? (int)floor((L + 70.0) * 10.0) : (int)llround((L + 70.0) * 10.0);"
).replace(
    """    double sum_w = 0.0;
    for (int j = 0; j < DET3_BOX_LEN; j++) {
        int idx = (st->p512_idx - 1 - DET3_BOX_DELAY - j) & (DET3_RING_LEN - 1);
        sum_w += st->p512_ring[idx];
    }
    double p_m = sum_w / (double)DET3_BOX_LEN;""",
    """    double sum_w = 0.0;
    if (g_win_mode == 0) {
        for (int j = 0; j < g_box_len; j++) {
            int idx = (st->p512_idx - 1 - g_box_delay - j) & (DET3_RING_LEN - 1);
            sum_w += st->p512_ring[idx];
        }
        sum_w /= (double)g_box_len;
    } else if (g_win_mode == 1) {
        /* Exact 19200-sample (400 ms) ITU-R BS.1770 momentary block? No, try triangular/Hann */
        double wn = 0.0;
        for (int j = 0; j < g_box_len; j++) {
            double w = 0.5 - 0.5 * cos(2.0 * M_PI * (j + 0.5) / (double)g_box_len);
            int idx = (st->p512_idx - 1 - g_box_delay - j) & (DET3_RING_LEN - 1);
            sum_w += w * st->p512_ring[idx];
            wn += w;
        }
        sum_w /= wn;
    }
    double p_m = sum_w;"""
).replace(
    "    if (st->det3_k >= 4 && L_m > -70.0) {",
    "    if (st->det3_k >= g_push_k && L_m > -70.0) {"
).replace(
    "        int b_min = det3_l2bin(L_gate_ref - 20.0);",
    "        int b_min = det3_l2bin(L_gate_ref - g_rel_gate);"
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
    """            if (st->L_I > st->L_d3_track) {
                if ((L_fast - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                }
            }""",
    """            if (st->L_I > st->L_d3_track) {
                if (g_rise_mode == 0) {
                    if ((L_fast - 2.0) >= st->L_I) st->L_d3_track = st->L_I;
                } else {
                    double cap = L_fast - 2.0;
                    if (cap > st->L_d3_track) st->L_d3_track = (st->L_I < cap) ? st->L_I : cap;
                }
            }"""
).replace(
    "            if (st->det3_k >= 5) {",
    "            if (st->det3_k >= g_out_k) {"
).replace(
    "if (st->sample_idx > 0ULL && st->det3_k >= 5 && st->L_I > st->L_d3_track) {",
    "if (st->sample_idx > 0ULL && st->det3_k >= g_out_k && st->L_I > st->L_d3_track) {"
).replace(
    """                        if ((L_fast - 2.0) >= st->L_I) {
                            st->L_d3_track = st->L_I;
                            st->L_det3 = st->L_d3_track;
                        }""",
    """                        if (g_rise_mode == 0) {
                            if ((L_fast - 2.0) >= st->L_I) { st->L_d3_track = st->L_I; st->L_det3 = st->L_d3_track; }
                        } else {
                            double cap = L_fast - 2.0;
                            if (cap > st->L_d3_track) { st->L_d3_track = (st->L_I < cap) ? st->L_I : cap; st->L_det3 = st->L_d3_track; }
                        }"""
) + """
void set_b3_params(int delay, int len, int pk, int ok, double r0, double r1, int rmode, int wmode, double winit, int bcent, double rgate) {
    g_box_delay = delay; g_box_len = len; g_push_k = pk; g_out_k = ok;
    g_r0 = r0; g_r1 = r1; g_rise_mode = rmode; g_win_mode = wmode;
    g_w_init = winit; g_bin_center = bcent; g_rel_gate = rgate;
}
"""

c_path = SCRATCH / "p200_sweep.c"
so_path = SCRATCH / "libp200_sweep.dylib"
c_path.write_text(c_harness)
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
lib.set_b3_params.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double]

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
data = {}
for clip in clips:
    d = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    data[clip] = (oracle.read_f32(d/"00_in.f32"), oracle.read_f32(d/"01_Norm.f32"))

# Also prepare B3 step-down -14 -> -34
SR = 48000
n_seg = 120 * 4096
a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0)
x_b3 = array.array("f", [0.0]*(2*2*n_seg))
for i in range(2*n_seg):
    s = math.sin(2*math.pi*1000.0*i/SR)*(a14 if i < n_seg else a34)
    x_b3[2*i] = s; x_b3[2*i+1] = s
ref_b3 = oracle.run_box("Norm", x_b3, 2, block_size=512)

def eval_cfg(label, delay=26, len_=75, pk=4, ok=5, r0=1.25, r1=3.25, rmode=0, wmode=0, winit=11.71875, bcent=0, rgate=20.0):
    lib.set_b3_params(delay, len_, pk, ok, r0, r1, rmode, wmode, winit, bcent, rgate)
    snrs = []
    parts = []
    for clip in clips:
        xin, ref = data[clip]
        nf = len(xin)//2
        out = array.array("f", [0.0])*(2*nf)
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
        lib.norm_process_interleaved(st, (ctypes.c_float*len(xin)).from_buffer(xin), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
        lib.norm_destroy(st)
        s = oracle.compare_f32(ref, out)["snr_db"]
        snrs.append(s)
        parts.append(f"{clip[:4]}={s:5.2f}")
    # b3 step-down
    nf = len(x_b3)//2
    out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x_b3)).from_buffer(x_b3), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
    lib.norm_destroy(st)
    sb3 = oracle.compare_f32(ref_b3, out)["snr_db"]
    print(f"{label:28s}: mean={sum(snrs)/5:6.2f} | " + " ".join(parts) + f" | B3sd={sb3:5.2f}")

eval_cfg("baseline (d=26,L=75,rm=0)")
for d in (22, 23, 24, 25, 26):
    eval_cfg(f"delay={d}, L=75", delay=d, len_=75)
for L in (75, 80, 84, 88, 92, 96):
    eval_cfg(f"delay=24, L={L}", delay=24, len_=L)
eval_cfg("delay=24, L=75, rmode=1", delay=24, len_=75, rmode=1)
eval_cfg("delay=25, L=75, rmode=1", delay=25, len_=75, rmode=1)
eval_cfg("delay=24, L=80, rmode=1", delay=24, len_=80, rmode=1)
eval_cfg("delay=24, L=75, bcent=1", delay=24, len_=75, bcent=1)
for r0, r1 in [(1.0, 3.0), (1.0, 2.5), (1.1, 3.0), (0.8, 2.8), (1.0, 2.0)]:
    eval_cfg(f"d=24,L=75,R=[{r0},{r1}]", delay=24, len_=75, r0=r0, r1=r1)
for rg in (18.0, 20.0, 22.0, 24.0):
    eval_cfg(f"d=24,L=75,rg={rg}", delay=24, len_=75, rgate=rg)
for winit in (11.71875, 13.0, 14.0, 15.0):
    eval_cfg(f"d=24,L=75,W0={winit:.2f},rm=1", delay=24, len_=75, winit=winit, rmode=1)
