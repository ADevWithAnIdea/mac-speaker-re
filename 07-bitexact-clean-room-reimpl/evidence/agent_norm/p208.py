import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# Test shifting p512_ring (and optionally p_gate) on quiet-onset -1.5 dB drop,
# PLUS test exact tau(CDF) curve shapes (linear in R on [1.25, 3.50] vs cubic/smoothstep in cdf)
c_mod = c_src.replace(
    "#define DET3_BOX_DELAY  26\n#define DET3_BOX_LEN    75",
    "#define DET3_BOX_DELAY  25\n#define DET3_BOX_LEN    74\nstatic int g_shift_ring = 0;\nstatic int g_shift_pgate = 0;\nstatic double g_r0 = 1.25;\nstatic double g_r1 = 3.25;\nstatic int g_tau_shape = 0;\nstatic double g_tau_gate = 1.0;\nstatic int g_pgate_src = 0;"
).replace(
    "st->acc512_sum += p;",
    "st->acc512_sum += (double)st->p_fast;"
).replace(
    "st->a_gate = exp(-dt4k / 1.0);",
    "st->a_gate = exp(-dt4k / g_tau_gate);"
).replace(
    "st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;",
    "double p_gsrc = (g_pgate_src == 0) ? p_m : st->p512_ring[(st->p512_idx - 1) & (DET3_RING_LEN - 1)];\n    st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_gsrc;"
).replace(
    """            if (R >= 3.25) {
                tau = 2.0;
            } else if (R > 1.25) {
                tau = 5.0 - 3.0 * (R - 1.25) / 2.0;
            }""",
    """            if (g_tau_shape == 0) {
                if (R >= g_r1) tau = 2.0;
                else if (R > g_r0) tau = 5.0 - 3.0 * (R - g_r0) / (g_r1 - g_r0);
            } else if (g_tau_shape == 1) {
                /* Quadratic in R on [1.20, 3.55] matching p205 curvature */
                if (R >= 3.55) tau = 2.0;
                else if (R > 1.20) {
                    double u = (R - 1.20) / (3.55 - 1.20);
                    tau = 5.0 - 3.0 * (0.65 * u + 0.35 * u * u);
                }
            } else if (g_tau_shape == 2) {
                /* Linear in 1/(1-cdf)^2 or smoothstep in cdf on [0.55, 0.78] */
                if (cdf >= 0.78) tau = 2.0;
                else if (cdf > 0.55) {
                    double u = (cdf - 0.55) / (0.78 - 0.55);
                    tau = 5.0 - 3.0 * (u * u);
                }
            }"""
).replace(
    "            memcpy(st->hist_w, new_w, sizeof(new_w));",
    """            memcpy(st->hist_w, new_w, sizeof(new_w));
            if (g_shift_ring) {
                double sc = pow(10.0, -drop / 10.0);
                for (int j = 0; j < DET3_RING_LEN; j++) st->p512_ring[j] *= sc;
            }
            if (g_shift_pgate) {
                st->p_gate *= pow(10.0, -drop / 10.0);
            }"""
) + """
void set_p208(int sring, int spg, double r0, double r1, int tshape, double tgate, int pgsrc) {
    g_shift_ring = sring; g_shift_pgate = spg; g_r0 = r0; g_r1 = r1;
    g_tau_shape = tshape; g_tau_gate = tgate; g_pgate_src = pgsrc;
}
"""
c_path = SCRATCH / "p208_test.c"
so_path = SCRATCH / "libp208_test.dylib"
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
lib.set_p208.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_int]

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
data = {}
for clip in clips:
    d = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    data[clip] = (oracle.read_f32(d/"00_in.f32"), oracle.read_f32(d/"01_Norm.f32"))

def run_cfg(label, sring=0, spg=0, r0=1.25, r1=3.25, tshape=0, tgate=1.0, pgsrc=0):
    lib.set_p208(sring, spg, r0, r1, tshape, tgate, pgsrc)
    snrs = []; parts = []
    for clip in clips:
        xin, ref = data[clip]
        nf = len(xin)//2; out = array.array("f", [0.0])*(2*nf)
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
        lib.norm_process_interleaved(st, (ctypes.c_float*len(xin)).from_buffer(xin), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
        lib.norm_destroy(st)
        s = oracle.compare_f32(ref, out)["snr_db"]; snrs.append(s); parts.append(f"{clip[:4]}={s:5.2f}")
    print(f"{label:30s}: mean={sum(snrs)/5:6.2f} | " + " ".join(parts))

run_cfg("base (pf2 d=25 L=74)")
run_cfg("shift_ring=1", sring=1)
run_cfg("shift_ring=1, shift_pgate=1", sring=1, spg=1)
run_cfg("R=[1.25,3.50]", r0=1.25, r1=3.50)
run_cfg("shift_ring=1, R=[1.25,3.50]", sring=1, r0=1.25, r1=3.50)
run_cfg("shift_ring=1, tshape=1 (quad)", sring=1, tshape=1)
run_cfg("shift_ring=1, tshape=2 (u^2)", sring=1, tshape=2)
run_cfg("shift_ring=1, tgate=0.8", sring=1, tgate=0.8)
run_cfg("shift_ring=1, tgate=1.2", sring=1, tgate=1.2)
run_cfg("shift_ring=1, pgsrc=1 (p512)", sring=1, pgsrc=1)
