import array, ctypes, math, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
lib = ctypes.CDLL(str(SCRATCH / "libp235_test.dylib"))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p235.argtypes = [ctypes.c_double, ctypes.c_double]

def run_m(x, bs=512, p28=-18.0):
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, bs)
    lib.norm_destroy(st)
    return out

def block_err_profile(name, ref, pred, bs=512):
    nf = len(ref)//2; nb = nf // bs
    b_e = []
    tot_e = 0.0; tot_s = 0.0
    for b in range(nb):
        i0, i1 = 2*b*bs, 2*(b+1)*bs
        e = sum((ref[i]-pred[i])**2 for i in range(i0, i1))
        s = sum(ref[i]**2 for i in range(i0, i1))
        tot_e += e; tot_s += s
        b_e.append((e, b, math.sqrt(e/(2*bs))))
    b_e.sort(reverse=True)
    snr = 10*math.log10(tot_s/max(tot_e, 1e-30))
    # Also by 8-block (k) chunks
    k_e = []
    for k in range(nb//8):
        i0, i1 = 2*k*4096, 2*(k+1)*4096
        e = sum((ref[i]-pred[i])**2 for i in range(i0, i1))
        k_e.append((e/max(tot_e,1e-30)*100.0, k, math.sqrt(e/8192)))
    k_e.sort(reverse=True)
    top_k = ", ".join(f"k={k}({pct:.1f}%)" for pct, k, _ in k_e[:8])
    print(f"  {name:24s} SNR={snr:6.2f} dB | top k: {top_k}")

SR = 48000
n_seg = 120 * 4096; a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0); a54 = 10.0**(-54.0/20.0)
x_sd = array.array("f", [0.0]*(2*2*n_seg))
x_rg = array.array("f", [0.0]*(2*2*n_seg))
for i in range(2*n_seg):
    s = math.sin(2.0*math.pi*1000.0*i/SR)
    x_sd[2*i] = x_sd[2*i+1] = s * (a14 if i < n_seg else a34)
    x_rg[2*i] = x_rg[2*i+1] = s * (a14 if i < n_seg else a54)
y_sd = oracle.run_box("Norm", x_sd, 2, block_size=512)
y_rg = oracle.run_box("Norm", x_rg, 2, block_size=512)

print("=== 1. B3 STEP-DOWN & REL-GATE ERROR PROFILES (R[1.27, 3.18]) ===")
lib.set_p235(1.27, 3.18)
block_err_profile("B3 step-down", y_sd, run_m(x_sd, 512))
block_err_profile("B3 rel-gate", y_rg, run_m(x_rg, 512))

# Also check B3 step-down with p28=-14!
y_sd14 = oracle.run_box("Norm", x_sd, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
block_err_profile("B3 step-down(p28=-14)", y_sd14, run_m(x_sd, 512, -14.0))

print("\n=== 2. 5 REAL TRACKS ERROR PROFILES: OLD R[1.25,3.35] vs NEW R[1.27,3.18] ===")
for t in ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]:
    xin = oracle.read_f32(oracle.CAPTURES_DIR/f"{t}_v100_Poff/00_in.f32")
    ref = oracle.read_f32(oracle.CAPTURES_DIR/f"{t}_v100_Poff/01_Norm.f32")
    lib.set_p235(1.25, 3.35)
    block_err_profile(f"{t} OLD", ref, run_m(xin, 512))
    lib.set_p235(1.27, 3.18)
    block_err_profile(f"{t} NEW", ref, run_m(xin, 512))
