import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# Build candidate production kernel with ALL verified breakthroughs:
# 1. vDSP_biquadm (2 sec x 2 ch) for sidechain weighting (Stage 1 -> Stage 2)
# 2. vDSP_biquadm (1 sec x 1 ch) for 30.0 ms p_fast power LPF! (145.4 dB / 2 ULP at 4 kHz, 139.6 dB / 6 ULP at 80 Hz!)
# 3. Branch 1: max(p_fast) over i%64==0 per chunk + Forward Euler det1_tau
# 4. Branch 2: 95-blk median on p_fast at i%512==0, test tau_b2 = 2.3157 vs 2.3181 vs 2.3162
# 5. Branch 3: 600-hop (64-samp = 0.800s) boxcar of p_fast -> 3-slot 4096-samp FIFO (shifted -1.5 dB on quiet-onset!)
#    -> ungated CDF -> tau(R) [1.25, 3.35] -> 701-bin 0.1 dB histogram [-70, 0] LKFS, W_init = 1.0/dt4k, p_gate 1.0s on delayed p_m (-20 dB gate)
c_new = c_src.replace(
    "#define DET3_BOX_DELAY  26\n#define DET3_BOX_LEN    75",
    """#define DET3_PF64_RING  1024
#define DET3_BOX64_LEN  600  /* 600 * 64 = 38400 samples = 0.8000 s */
#define DET3_FIFO_LEN   3
static double g_tau_b2 = 2.3157;
static float g_pf_init = 0.0f;"""
).replace(
    "    vDSP_biquadm_Setup sc_setup;",
    "    vDSP_biquadm_Setup sc_setup;\n    vDSP_biquadm_Setup pf_setup;"
).replace(
    "    double p512_ring[DET3_RING_LEN];\n    int p512_idx;",
    "    double pf64_ring[DET3_PF64_RING];\n    int pf64_idx;\n    double pm_fifo[DET3_FIFO_LEN];"
).replace(
    "    st->sc_setup = vDSP_biquadm_CreateSetup(scm, 2, 2);",
    """    st->sc_setup = vDSP_biquadm_CreateSetup(scm, 2, 2);
    if (st->pf_setup) { vDSP_biquadm_DestroySetup(st->pf_setup); st->pf_setup = NULL; }
    float a_pf_f = (float)exp(-1.0 / (st->sr * 0.030));
    float b_pf_f = 1.0f - a_pf_f;
    double pfc[5] = { (double)b_pf_f, 0.0, 0.0, -(double)a_pf_f, 0.0 };
    st->pf_setup = vDSP_biquadm_CreateSetup(pfc, 1, 1);"""
).replace(
    "    st->c_b2 = 1.0 - exp(-512.0 / (st->sr * 2.3157));",
    "    st->c_b2 = 1.0 - exp(-512.0 / (st->sr * g_tau_b2));"
).replace(
    "    memset(st->p512_ring, 0, sizeof(st->p512_ring));\n    st->p512_idx = 0;",
    "    memset(st->pf64_ring, 0, sizeof(st->pf64_ring));\n    st->pf64_idx = 0;\n    memset(st->pm_fifo, 0, sizeof(st->pm_fifo));"
).replace(
    "    if (st->sc_setup) vDSP_biquadm_DestroySetup(st->sc_setup);",
    "    if (st->sc_setup) vDSP_biquadm_DestroySetup(st->sc_setup);\n    if (st->pf_setup) vDSP_biquadm_DestroySetup(st->pf_setup);"
).replace(
    """    double sum_w = 0.0;
    for (int j = 0; j < DET3_BOX_LEN; j++) {
        int idx = (st->p512_idx - 1 - DET3_BOX_DELAY - j) & (DET3_RING_LEN - 1);
        sum_w += st->p512_ring[idx];
    }
    double p_m = sum_w / (double)DET3_BOX_LEN;""",
    """    double sum_w = 0.0;
    for (int j = 0; j < DET3_BOX64_LEN; j++) {
        int idx = (st->pf64_idx - 1 - j) & (DET3_PF64_RING - 1);
        sum_w += st->pf64_ring[idx];
    }
    double p_m_now = sum_w / (double)DET3_BOX64_LEN;
    double p_m = st->pm_fifo[0];
    for (int j = 0; j < DET3_FIFO_LEN - 1; j++) st->pm_fifo[j] = st->pm_fifo[j + 1];
    st->pm_fifo[DET3_FIFO_LEN - 1] = p_m_now;"""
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
    """            if (R >= 3.35) {
                tau = 2.0;
            } else if (R > 1.25) {
                tau = 5.0 - 3.0 * (R - 1.25) / (3.35 - 1.25);
            }"""
).replace(
    """static void step_512_end(NormState *st, double p512) {
    st->p512_ring[st->p512_idx & (DET3_RING_LEN - 1)] = p512;
    st->p512_idx++;""",
    """static void step_512_end(NormState *st) {"""
).replace(
    "            memcpy(st->hist_w, new_w, sizeof(new_w));",
    """            memcpy(st->hist_w, new_w, sizeof(new_w));
            double sc = pow(10.0, -drop / 10.0);
            for (int j = 0; j < DET3_FIFO_LEN; j++) st->pm_fifo[j] *= sc;"""
).replace(
    """            const float *sc_in[2] = { xL, xR };
            float *sc_out[2] = { wL, wR };
            vDSP_biquadm(st->sc_setup, sc_in, 1, sc_out, 1, n);

            float pf_hop_max = -1.0f;
            int hop64_cnt = 0;

            for (size_t i = 0; i < n; i++) {
                float wlf = wL[i];
                float wrf = wR[i];
                float pf_in = wlf * wlf + wrf * wrf;
                st->p_fast = fmaf(a_pf, st->p_fast, b_pf * pf_in);
                double p = (double)wlf * (double)wlf + (double)wrf * (double)wrf;

                if ((st->sample_idx & 63ULL) == 0ULL) {
                    if (st->p_fast > pf_hop_max) pf_hop_max = st->p_fast;
                    hop64_cnt++;
                }""",
    """            const float *sc_in[2] = { xL, xR };
            float *sc_out[2] = { wL, wR };
            vDSP_biquadm(st->sc_setup, sc_in, 1, sc_out, 1, n);

            float p_buf[512], pf_buf[512];
            for (size_t i = 0; i < n; i++) p_buf[i] = wL[i] * wL[i] + wR[i] * wR[i];
            const float *pf_in_p[1] = { p_buf };
            float *pf_out_p[1] = { pf_buf };
            vDSP_biquadm(st->pf_setup, pf_in_p, 1, pf_out_p, 1, n);

            float pf_hop_max = -1.0f;
            int hop64_cnt = 0;

            for (size_t i = 0; i < n; i++) {
                st->p_fast = pf_buf[i];

                if ((st->sample_idx & 63ULL) == 0ULL) {
                    if (st->p_fast > pf_hop_max) pf_hop_max = st->p_fast;
                    hop64_cnt++;
                    st->pf64_ring[st->pf64_idx & (DET3_PF64_RING - 1)] = (double)st->p_fast;
                    st->pf64_idx++;
                }"""
).replace(
    """                st->acc512_sum += p;
                st->acc512_cnt++;
                if (st->acc512_cnt == 512) {
                    step_512_end(st, st->acc512_sum / 512.0);
                    st->acc512_sum = 0.0;
                    st->acc512_cnt = 0;
                }""",
    """                st->acc512_cnt++;
                if (st->acc512_cnt == 512) {
                    step_512_end(st);
                    st->acc512_cnt = 0;
                }"""
) + """
void set_tau_b2(double t) { g_tau_b2 = t; }
"""

c_path = SCRATCH / "p219_cand.c"
so_path = SCRATCH / "libp219_cand.dylib"
c_path.write_text(c_new)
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
lib.set_tau_b2.argtypes = [ctypes.c_double]

def run_m(x, bs=512, p28=-18.0):
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, bs)
    lib.norm_destroy(st)
    return out

SR = 48000; DC = 1.0/65536.0
print("=== 1. BRANCH 1 & 2 PRECISION WITH vDSP_biquadm FOR p_fast ===")
n = 4096
for freq in (80.0, 1000.0, 4000.0):
    x = array.array("f", [0.0]*(2*n))
    for i in range(n): x[2*i] = math.sin(2*math.pi*freq*i/SR); x[2*i+1] = DC
    for bs in ((64, 256, 512) if freq == 1000.0 else (512,)):
        r = oracle.compare_f32(oracle.run_box("Norm", x, 2, block_size=bs), run_m(x, bs))
        print(f"  {int(freq):4d}Hz onset (bs={bs:3d}): SNR={r['snr_db']:6.2f} dB max_ulp={r['max_ulp']:3d} max_abs={r['max_abs']:.2e}")

# Cold release & mid-adapt
n_rel = int(SR*0.6); a60 = 10.0**(-60.0/20.0); a24 = 10.0**(-24.0/20.0)
x_rel = array.array("f", [0.0]*(2*n_rel))
x_mid = array.array("f", [0.0]*(2*n_rel))
for i in range(n_rel):
    s = math.sin(2*math.pi*1000.0*i/SR)
    x_rel[2*i] = x_rel[2*i+1] = s * (1.0 if i < int(SR*0.2) else a60)
    x_mid[2*i] = x_mid[2*i+1] = s * (1.0 if i < int(SR*0.1) else a24)
for bs in (64, 512):
    r = oracle.compare_f32(oracle.run_box("Norm", x_rel, 2, block_size=bs), run_m(x_rel, bs))
    print(f"  1kHz 0->-60 rel (bs={bs:3d}): SNR={r['snr_db']:6.2f} dB max_ulp={r['max_ulp']:3d} max_abs={r['max_abs']:.2e}")
for bs in (32, 64, 256, 512):
    r = oracle.compare_f32(oracle.run_box("Norm", x_mid, 2, block_size=bs), run_m(x_mid, bs))
    print(f"  1kHz 0->-24 mid (bs={bs:3d}): SNR={r['snr_db']:6.2f} dB max_ulp={r['max_ulp']:3d} max_abs={r['max_abs']:.2e}")

# Branch 2 attack & release
n_b2 = 64*512; x_b2 = array.array("f", [0.0]*(2*n_b2))
for i in range(n_b2): x_b2[2*i] = x_b2[2*i+1] = 0.25 * math.sin(2*math.pi*1000.0*i/SR)
r = oracle.compare_f32(oracle.run_box("Norm", x_b2, 2, block_size=512), run_m(x_b2, 512))
print(f"  B2 -12dBFS attack (bs=512): SNR={r['snr_db']:6.2f} dB max_ulp={r['max_ulp']:3d} max_abs={r['max_abs']:.2e}")

# Sweep tau_b2 on isolated B2 release
n1 = 75*512; n2 = 150*512; a12 = 10.0**(-12.0/20.0); a36 = 10.0**(-36.0/20.0)
x_b2r = array.array("f", [0.0]*(2*(n1+n2)))
for i in range(n1+n2): x_b2r[2*i] = x_b2r[2*i+1] = math.sin(2*math.pi*1000.0*i/SR) * (a12 if i < n1 else a36)
yo_b2r = oracle.run_box("Norm", x_b2r, 2, block_size=512, overrides=[("Norm", 28, -36.0)])
for tb2 in (2.302585, 2.3157, 2.316245, 2.3170, 2.3175, 2.3180, 2.3185):
    lib.set_tau_b2(tb2)
    yp = run_m(x_b2r, 512, p28=-36.0)
    r = oracle.compare_f32(yo_b2r[2*120*512:2*170*512], yp[2*120*512:2*170*512])
    print(f"  B2 rel tau={tb2:.6f}: SNR={r['snr_db']:6.2f} dB max_ulp={r['max_ulp']:3d} max_abs={r['max_abs']:.2e}")
