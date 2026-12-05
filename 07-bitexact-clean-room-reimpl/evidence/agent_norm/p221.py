import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = (SCRATCH / "p219_cand.c").read_text()

# Add exact tau_b2 check + exact p_fast(0) init (via vDSP_biquadm or scalar warmup) + test sample-accurate 38400-sample boxcar of p_fast!
c_mod = c_src.replace(
    "static float g_pf_init = 0.0f;",
    """static float g_pf_init = 0.0f;
static int g_box_exact = 0;
static double g_pf_samp_ring[65536];
static int g_pf_samp_idx = 0;
static double g_pf_samp_sum = 0.0;"""
).replace(
    "    st->pf_setup = vDSP_biquadm_CreateSetup(pfc, 1, 1);",
    """    st->pf_setup = vDSP_biquadm_CreateSetup(pfc, 1, 1);
    if (g_pf_init > 0.0f) {
        /* Pre-charge vDSP_biquadm state to steady-state g_pf_init by feeding constant g_pf_init?
         * Actually for 1-pole b0=1-a, a1=-a, a single sample of g_pf_init/b0 sets z1=a*g_pf_init!
         * Or just feed 10000 samples of g_pf_init. Even simpler: 1 sample of (g_pf_init / b_pf_f) gives exact state y = g_pf_init!
         */
        float x_pre[1] = { g_pf_init / b_pf_f }, y_pre[1] = { 0.0f };
        const float *pi[1] = { x_pre }; float *po[1] = { y_pre };
        vDSP_biquadm(st->pf_setup, pi, 1, po, 1, 1);
    }
    memset(g_pf_samp_ring, 0, sizeof(g_pf_samp_ring));
    g_pf_samp_idx = 0; g_pf_samp_sum = 0.0;"""
).replace(
    """    double sum_w = 0.0;
    for (int j = 0; j < DET3_BOX64_LEN; j++) {
        int idx = (st->pf64_idx - 1 - j) & (DET3_PF64_RING - 1);
        sum_w += st->pf64_ring[idx];
    }
    double p_m_now = sum_w / (double)DET3_BOX64_LEN;""",
    """    double p_m_now = 0.0;
    if (g_box_exact) {
        p_m_now = g_pf_samp_sum / 38400.0;
    } else {
        double sum_w = 0.0;
        for (int j = 0; j < DET3_BOX64_LEN; j++) {
            int idx = (st->pf64_idx - 1 - j) & (DET3_PF64_RING - 1);
            sum_w += st->pf64_ring[idx];
        }
        p_m_now = sum_w / (double)DET3_BOX64_LEN;
    }"""
).replace(
    "                st->p_fast = pf_buf[i];",
    """                st->p_fast = pf_buf[i];
                if (g_box_exact) {
                    int old_i = (g_pf_samp_idx - 38400) & 65535;
                    if (g_pf_samp_idx >= 38400) g_pf_samp_sum -= g_pf_samp_ring[old_i];
                    g_pf_samp_ring[g_pf_samp_idx & 65535] = (double)st->p_fast;
                    g_pf_samp_sum += (double)st->p_fast;
                    g_pf_samp_idx++;
                }"""
) + """
void set_p221(double tb2, float pf_init, int box_exact) { g_tau_b2 = tb2; g_pf_init = pf_init; g_box_exact = box_exact; }
"""
c_path = SCRATCH / "p221_test.c"
so_path = SCRATCH / "libp221_test.dylib"
c_path.write_text(c_mod)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p221.argtypes = [ctypes.c_double, ctypes.c_float, ctypes.c_int]

def run_m(x, bs=512, p28=-18.0):
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, bs)
    lib.norm_destroy(st)
    return out

SR = 48000
print("=== 1. ULTRA-FINE tau_b2 SWEEP (2.31596 .. 2.31604) ===")
n1 = 75*512; n2 = 150*512; a12 = 10.0**(-12.0/20.0); a36 = 10.0**(-36.0/20.0)
x_b2r = array.array("f", [0.0]*(2*(n1+n2)))
for i in range(n1+n2): x_b2r[2*i] = x_b2r[2*i+1] = math.sin(2*math.pi*1000.0*i/SR) * (a12 if i < n1 else a36)
yo512 = oracle.run_box("Norm", x_b2r, 2, block_size=512, overrides=[("Norm", 28, -36.0)])
for tb2 in (2.31596, 2.31598, 2.31599, 2.31600, 2.31601, 2.31602, 2.31603):
    lib.set_p221(tb2, 0.0, 0)
    r = oracle.compare_f32(yo512[2*120*512:2*170*512], run_m(x_b2r, 512, -36.0)[2*120*512:2*170*512])
    print(f"  tau={tb2:.5f}: SNR={r['snr_db']:6.2f} dB max_ulp={r['max_ulp']:3d} max_abs={r['max_abs']:.2e}")

print("\n=== 2. TEST p_fast(0) ON B3 QUIET-ONSET (-0.139 dB t=0 SILENCE!) & 1kHz ONSET ===")
n_sil = 100*512; n_q = 50*512; a40 = 10.0**(-40.0/20.0)
x_on = array.array("f", [0.0]*(2*(n_sil+n_q)))
for i in range(n_sil, n_sil+n_q): x_on[2*i] = x_on[2*i+1] = math.sin(2*math.pi*1000.0*i/SR)*a40
yo_on = oracle.run_box("Norm", x_on, 2, block_size=512)
x_1k = array.array("f", [0.0]*(2*4096))
for i in range(4096): x_1k[2*i] = math.sin(2*math.pi*1000.0*i/SR); x_1k[2*i+1] = 1.0/65536.0
yo_1k = oracle.run_box("Norm", x_1k, 2, block_size=512)
for pfi in (0.0, 1e-7, 1.17246e-7, 1.3e-7, 1.5e-7, 1.8e-7, 2.0e-7):
    lib.set_p221(2.31600, pfi, 0)
    ron = oracle.compare_f32(yo_on, run_m(x_on, 512))
    r1k = oracle.compare_f32(yo_1k, run_m(x_1k, 512))
    print(f"  pf_init={pfi:.3e}: quiet_onset={ron['snr_db']:6.2f} dB (max={ron['max_abs']:.2e}) | 1k_onset={r1k['snr_db']:6.2f}({r1k['max_ulp']}u)")

print("\n=== 3. COMPARE 600-hop vs EXACT 38400-SAMPLE BOXCAR AT bs=512 AND bs=256 ===")
clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
for box_ex in (0, 1):
    lib.set_p221(2.31600, 0.0, box_ex)
    for bs in (512, 256):
        snrs = []; parts = []
        for clip in clips:
            d = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
            xin = oracle.read_f32(d/"00_in.f32")
            ref = oracle.read_f32(d/"01_Norm.f32") if bs == 512 else oracle.run_box("Norm", xin, 2, block_size=bs)
            s = oracle.compare_f32(ref, run_m(xin, bs))["snr_db"]
            snrs.append(s); parts.append(f"{clip[:4]}={s:5.2f}")
        print(f"  box_exact={box_ex} bs={bs:3d}: mean={sum(snrs)/5:6.2f} dB | " + " ".join(parts))
