import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
lib = ctypes.CDLL(str(SCRATCH / "libp266_test.dylib"))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p266.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double]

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
a28 = 10.0**(-28.0/20.0); a22 = 10.0**(-22.0/20.0); a20 = 10.0**(-20.0/20.0); a30 = 10.0**(-30.0/20.0)
x_sd = array.array("f", [0.0]*(2*2*n_seg)); x_rg = array.array("f", [0.0]*(2*2*n_seg))
x_up = array.array("f", [0.0]*(2*2*n_seg)); x_3l = array.array("f", [0.0]*(2*240*4096))
for i in range(2*n_seg):
    s = math.sin(2.0*math.pi*1000.0*i/SR)
    x_sd[2*i] = x_sd[2*i+1] = s * (a14 if i < n_seg else a34)
    x_rg[2*i] = x_rg[2*i+1] = s * (a14 if i < n_seg else a54)
    x_up[2*i] = x_up[2*i+1] = s * (a28 if i < n_seg else a22)
    k = i // 4096; x_3l[2*i] = x_3l[2*i+1] = s * (a14 if k < 96 else (a20 if k < 144 else a30))
y_sd = oracle.run_box("Norm", x_sd, 2, block_size=512)
y_rg = oracle.run_box("Norm", x_rg, 2, block_size=512)
y_up = oracle.run_box("Norm", x_up, 2, block_size=512, overrides=[("Norm", 28, -28.0)])
y_3l = oracle.run_box("Norm", x_3l, 2, block_size=512, overrides=[("Norm", 28, -14.0)])

print("=== 1. FINE SWEEP OF ws (W_init / 11.71875) WITH u0(pf) AND u4(m8), Wlt, R[1.27,3.18] ===")
print(f"{'ws & um':20s} | {'mean':>5s} | {'sys':>5s} {'spc':>5s} {'mus':>5s} {'str':>5s} {'spn':>5s} | {'sd':>5s} {'rg':>5s} {'up':>5s} {'3l':>5s}")
for um, uname in [(0, "u0(pf)"), (4, "u4(m8)")]:
    for ws in [0.92, 0.93, 0.94, 0.945, 0.950, 0.955, 0.960, 0.966, 0.975, 0.983, 1.000]:
        lib.set_p266(10.01, 2, um, 1, 1.27, 3.18, ws)
        snrs = [oracle.compare_f32(ref, run_m(xin, 512))["snr_db"] for _, xin, ref in loaded]
        sd = oracle.compare_f32(y_sd, run_m(x_sd, 512))["snr_db"]
        rg = oracle.compare_f32(y_rg, run_m(x_rg, 512))["snr_db"]
        up = oracle.compare_f32(y_up, run_m(x_up, 512, -28.0))["snr_db"]
        l3 = oracle.compare_f32(y_3l, run_m(x_3l, 512, -14.0))["snr_db"]
        print(f"{uname:7s} ws={ws:6.3f}   | {sum(snrs)/5:5.2f} | " + " ".join(f"{s:5.2f}" for s in snrs) + f" | {sd:5.2f} {rg:5.2f} {up:5.2f} {l3:5.2f}")
