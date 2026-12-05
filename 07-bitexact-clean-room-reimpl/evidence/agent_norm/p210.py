import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

c_mod = c_src.replace(
    "#define DET3_BOX_DELAY  26\n#define DET3_BOX_LEN    75",
    """#define DET3_BOX_DELAY  25
#define DET3_BOX_LEN    74
static int g_cdf_ungated = 0;
static int g_bi_off = 0;
static double g_r0 = 1.25;
static double g_r1 = 3.55;
static int g_tshape = 0;
static int g_shift_n = 256; /* how many recent 512-blocks of p512_ring to shift on -1.5 dB drop (or -1 for oldest/delay only) */
static int g_shift_mode = 0; /* 0: shift newest N; 1: shift ONLY indices [delay..delay+N-1] */"""
).replace(
    "st->acc512_sum += p;",
    "st->acc512_sum += (double)st->p_fast;"
).replace(
    """        int b_min = det3_l2bin(L_gate_ref - 20.0);
        int b_I = det3_l2bin(st->L_I);
        double Wtot = 0.0, Wle = 0.0;
        for (int j = b_min; j < DET3_HIST_BINS; j++) {
            Wtot += st->hist_w[j];
            if (j <= b_I) Wle += st->hist_w[j];
        }""",
    """        int b_min = det3_l2bin(L_gate_ref - 20.0);
        int b_I = det3_l2bin(st->L_I) + g_bi_off;
        if (b_I < 0) b_I = 0;
        if (b_I >= DET3_HIST_BINS) b_I = DET3_HIST_BINS - 1;
        int j0 = g_cdf_ungated ? 0 : b_min;
        double Wtot = 0.0, Wle = 0.0;
        for (int j = j0; j < DET3_HIST_BINS; j++) {
            Wtot += st->hist_w[j];
            if (j <= b_I) Wle += st->hist_w[j];
        }"""
).replace(
    """            if (R >= 3.25) {
                tau = 2.0;
            } else if (R > 1.25) {
                tau = 5.0 - 3.0 * (R - 1.25) / 2.0;
            }""",
    """            if (g_tshape == 0) {
                if (R >= g_r1) tau = 2.0;
                else if (R > g_r0) tau = 5.0 - 3.0 * (R - g_r0) / (g_r1 - g_r0);
            } else if (g_tshape == 1) {
                /* Exact fit to p205/p209: cdf in [0.55, 0.78] */
                if (cdf >= 0.78) tau = 2.0;
                else if (cdf > 0.55) {
                    double u = (cdf - 0.55) / (0.78 - 0.55);
                    tau = 5.0 - 3.0 * (0.28 * u + 0.72 * u * u);
                }
            }"""
).replace(
    "            memcpy(st->hist_w, new_w, sizeof(new_w));",
    """            memcpy(st->hist_w, new_w, sizeof(new_w));
            double sc = pow(10.0, -drop / 10.0);
            if (g_shift_mode == 0) {
                for (int k = 0; k < g_shift_n; k++) {
                    int idx = (st->p512_idx - 1 - k) & (DET3_RING_LEN - 1);
                    st->p512_ring[idx] *= sc;
                }
            } else {
                for (int k = g_shift_n; k < DET3_BOX_DELAY + DET3_BOX_LEN + 8; k++) {
                    int idx = (st->p512_idx - 1 - k) & (DET3_RING_LEN - 1);
                    st->p512_ring[idx] *= sc;
                }
            }"""
) + """
void set_p210(int ung, int bioff, double r0, double r1, int tshape, int sn, int smode) {
    g_cdf_ungated = ung; g_bi_off = bioff; g_r0 = r0; g_r1 = r1;
    g_tshape = tshape; g_shift_n = sn; g_shift_mode = smode;
}
"""
c_path = SCRATCH / "p210_test.c"
so_path = SCRATCH / "libp210_test.dylib"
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
lib.set_p210.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int]

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
data = {}
for clip in clips:
    d = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    data[clip] = (oracle.read_f32(d/"00_in.f32"), oracle.read_f32(d/"01_Norm.f32"))

def run_cfg(label, ung=0, bioff=0, r0=1.25, r1=3.25, tshape=0, sn=256, smode=0):
    lib.set_p210(ung, bioff, r0, r1, tshape, sn, smode)
    snrs = []; parts = []
    for clip in clips:
        xin, ref = data[clip]
        nf = len(xin)//2; out = array.array("f", [0.0])*(2*nf)
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
        lib.norm_process_interleaved(st, (ctypes.c_float*len(xin)).from_buffer(xin), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
        lib.norm_destroy(st)
        s = oracle.compare_f32(ref, out)["snr_db"]; snrs.append(s); parts.append(f"{clip[:4]}={s:5.2f}")
    print(f"{label:32s}: mean={sum(snrs)/5:6.2f} | " + " ".join(parts))

run_cfg("base R=[1.25,3.25] sn=256")
print("--- A. Test exact p209 tau(cdf) (tshape=1) with ungated & b_I + offset ---")
run_cfg("tshape=1 ung=0 bioff=0", ung=0, bioff=0, tshape=1)
run_cfg("tshape=1 ung=1 bioff=0", ung=1, bioff=0, tshape=1)
for off in (-5, 2, 5, 10, 15, 20):
    run_cfg(f"tshape=1 ung=0 bioff={off:+d}", ung=0, bioff=off, tshape=1)
for off in (2, 5, 10, 15):
    run_cfg(f"tshape=1 ung=1 bioff={off:+d}", ung=1, bioff=off, tshape=1)

print("--- B. Test ring shift span on -1.5 dB drop (speech!) ---")
for sm in (0, 1):
    for sn in (0, 16, 25, 32, 48, 64, 80, 100):
        run_cfg(f"sm={sm} sn={sn:3d}", sn=sn, smode=sm)
