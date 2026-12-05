import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# Implement exact 3-slot (configurable N-slot) p_m/L_m FIFO after the boxcar, shifted by -1.5 dB on quiet-onset drop!
c_mod = c_src.replace(
    "#define DET3_BOX_DELAY  26\n#define DET3_BOX_LEN    75",
    """#define DET3_BOX_DELAY  1
#define DET3_BOX_LEN    74
static int g_fifo_len = 3;
static int g_box_d = 1;
static int g_box_l = 74;
static int g_pgate_pre = 0; /* 0: p_gate on delayed p_m; 1: p_gate on undelayed p_m */
static int g_ungated = 1;
static double g_r0 = 1.25;
static double g_r1 = 3.35;
static double g_pm_fifo[8];"""
).replace(
    "st->L_det3 = st->exp_reset_lkfs;",
    "st->L_det3 = st->exp_reset_lkfs;\n    memset(g_pm_fifo, 0, sizeof(g_pm_fifo));"
).replace(
    "st->acc512_sum += p;",
    "st->acc512_sum += (double)st->p_fast;"
).replace(
    """    double sum_w = 0.0;
    for (int j = 0; j < DET3_BOX_LEN; j++) {
        int idx = (st->p512_idx - 1 - DET3_BOX_DELAY - j) & (DET3_RING_LEN - 1);
        sum_w += st->p512_ring[idx];
    }
    double p_m = sum_w / (double)DET3_BOX_LEN;
    double L_m = 10.0 * log10(p_m > 1e-18 ? p_m : 1e-18) - 0.691;

    /* 1.000 s relative-gate reference LPF directly on p_m (initialized at 0.0) */
    st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;""",
    """    double sum_w = 0.0;
    for (int j = 0; j < g_box_l; j++) {
        int idx = (st->p512_idx - 1 - g_box_d - j) & (DET3_RING_LEN - 1);
        sum_w += st->p512_ring[idx];
    }
    double p_m_now = sum_w / (double)g_box_l;
    double p_m;
    if (g_fifo_len > 0) {
        p_m = g_pm_fifo[0];
        for (int j = 0; j < g_fifo_len - 1; j++) g_pm_fifo[j] = g_pm_fifo[j + 1];
        g_pm_fifo[g_fifo_len - 1] = p_m_now;
    } else {
        p_m = p_m_now;
    }
    double L_m = 10.0 * log10(p_m > 1e-18 ? p_m : 1e-18) - 0.691;

    /* 1.000 s relative-gate reference LPF */
    double pg_in = g_pgate_pre ? p_m_now : p_m;
    st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * pg_in;"""
).replace(
    """        double Wtot = 0.0, Wle = 0.0;
        for (int j = b_min; j < DET3_HIST_BINS; j++) {
            Wtot += st->hist_w[j];
            if (j <= b_I) Wle += st->hist_w[j];
        }""",
    """        double Wtot = 0.0, Wle = 0.0;
        int j0 = g_ungated ? 0 : b_min;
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
) + """
void set_p213(int flen, int bd, int bl, int pgpre, int ung, double r0, double r1) {
    g_fifo_len = flen; g_box_d = bd; g_box_l = bl; g_pgate_pre = pgpre;
    g_ungated = ung; g_r0 = r0; g_r1 = r1;
}
"""
c_path = SCRATCH / "p213_fifo.c"
so_path = SCRATCH / "libp213_fifo.dylib"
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
lib.set_p213.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
data = {c: (oracle.read_f32(oracle.CAPTURES_DIR/f"{c}_v100_Poff/00_in.f32"),
            oracle.read_f32(oracle.CAPTURES_DIR/f"{c}_v100_Poff/01_Norm.f32")) for c in clips}

def run_cfg(label, flen=3, bd=1, bl=74, pgpre=0, ung=1, r0=1.25, r1=3.35):
    lib.set_p213(flen, bd, bl, pgpre, ung, r0, r1)
    snrs = []; parts = []
    for clip in clips:
        xin, ref = data[clip]
        nf = len(xin)//2; out = array.array("f", [0.0])*(2*nf)
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
        lib.norm_process_interleaved(st, (ctypes.c_float*len(xin)).from_buffer(xin), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
        lib.norm_destroy(st)
        s = oracle.compare_f32(ref, out)["snr_db"]; snrs.append(s); parts.append(f"{clip[:4]}={s:5.2f}")
    print(f"{label:32s}: mean={sum(snrs)/5:6.2f} | " + " ".join(parts))

for flen in (2, 3, 4):
    bd = 25 - 8 * flen
    if bd >= 0:
        run_cfg(f"fifo={flen} bd={bd} bl=74 pgpre=0", flen=flen, bd=bd, bl=74, pgpre=0)
        run_cfg(f"fifo={flen} bd={bd} bl=74 pgpre=1", flen=flen, bd=bd, bl=74, pgpre=1)
run_cfg("fifo=3 bd=1 bl=75 pgpre=0", flen=3, bd=1, bl=75, pgpre=0)
run_cfg("fifo=3 bd=0 bl=75 pgpre=0", flen=3, bd=0, bl=75, pgpre=0)
run_cfg("fifo=3 bd=1 bl=74 R=[1.25,3.25]", flen=3, bd=1, bl=74, r0=1.25, r1=3.25)
run_cfg("fifo=3 bd=1 bl=74 R=[1.25,3.40]", flen=3, bd=1, bl=74, r0=1.25, r1=3.40)
run_cfg("fifo=3 bd=1 bl=74 R=[1.25,3.45]", flen=3, bd=1, bl=74, r0=1.25, r1=3.45)
run_cfg("fifo=3 bd=1 bl=74 ung=0", flen=3, bd=1, bl=74, ung=0)
