import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# Test feeding p_fast into p512_ring (mode 1: p_fast sampled at i%512==0; mode 2: mean(p_fast) over 512 samples; mode 0: old mean(p))
c_mod = c_src.replace(
    "#define DET3_BOX_DELAY  26\n#define DET3_BOX_LEN    75",
    "static int g_delay = 24;\nstatic int g_len = 75;\nstatic int g_pf_mode = 1;\nstatic int g_push_k = 4;\nstatic int g_out_k = 5;"
).replace(
    "for (int j = 0; j < DET3_BOX_LEN; j++) {\n        int idx = (st->p512_idx - 1 - DET3_BOX_DELAY - j) & (DET3_RING_LEN - 1);\n        sum_w += st->p512_ring[idx];\n    }\n    double p_m = sum_w / (double)DET3_BOX_LEN;",
    "for (int j = 0; j < g_len; j++) {\n        int idx = (st->p512_idx - 1 - g_delay - j) & (DET3_RING_LEN - 1);\n        sum_w += st->p512_ring[idx];\n    }\n    double p_m = sum_w / (double)g_len;"
).replace(
    "if (st->det3_k >= 4 && L_m > -70.0) {",
    "if (st->det3_k >= g_push_k && L_m > -70.0) {"
).replace(
    "if (st->det3_k >= 5) {",
    "if (st->det3_k >= g_out_k) {"
).replace(
    "if (st->sample_idx > 0ULL && st->det3_k >= 5 && st->L_I > st->L_d3_track) {",
    "if (st->sample_idx > 0ULL && st->det3_k >= g_out_k && st->L_I > st->L_d3_track) {"
).replace(
    "                st->acc512_sum += p;\n                st->acc512_cnt++;\n                if (st->acc512_cnt == 512) {\n                    step_512_end(st, st->acc512_sum / 512.0);",
    "                st->acc512_sum += (g_pf_mode == 2) ? (double)st->p_fast : p;\n                st->acc512_cnt++;\n                if (st->acc512_cnt == 512) {\n                    double v512 = (g_pf_mode == 1) ? (double)st->p_fast : (st->acc512_sum / 512.0);\n                    step_512_end(st, v512);"
) + """
void set_cfg(int d, int l, int pf_mode, int pk, int ok) {
    g_delay = d; g_len = l; g_pf_mode = pf_mode; g_push_k = pk; g_out_k = ok;
}
"""
c_path = SCRATCH / "p202_pfbox.c"
so_path = SCRATCH / "libp202_pfbox.dylib"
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
lib.set_cfg.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
data = {}
for clip in clips:
    d = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    data[clip] = (oracle.read_f32(d/"00_in.f32"), oracle.read_f32(d/"01_Norm.f32"))

SR = 48000
n_seg = 120 * 4096
a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0)
x_b3 = array.array("f", [0.0]*(2*2*n_seg))
for i in range(2*n_seg):
    s = math.sin(2*math.pi*1000.0*i/SR)*(a14 if i < n_seg else a34)
    x_b3[2*i] = s; x_b3[2*i+1] = s
ref_b3 = oracle.run_box("Norm", x_b3, 2, block_size=512)

def run_cfg(label, d, l, pf_mode, pk=4, ok=5):
    lib.set_cfg(d, l, pf_mode, pk, ok)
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
    print(f"{label:26s}: mean={sum(snrs)/5:6.2f} | " + " ".join(parts) + f" | B3sd={sb3:5.2f}")

run_cfg("old raw-p d=26 L=75", 26, 75, 0)
for pf_mode in (1, 2):
    for d in (22, 23, 24, 25):
        for l in (74, 75, 76):
            run_cfg(f"pf={pf_mode} d={d} L={l}", d, l, pf_mode)
