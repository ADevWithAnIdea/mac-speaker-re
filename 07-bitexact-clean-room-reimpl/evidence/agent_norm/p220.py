import array, ctypes, math, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
lib = ctypes.CDLL(str(SCRATCH / "libp219_cand.dylib"))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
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

SR = 48000
print("=== 1. FINE SWEEP OF tau_b2 ON ISOLATED B2 RELEASE (-12 -> -36 dBFS, bs=512 & bs=256) ===")
n1 = 75*512; n2 = 150*512; a12 = 10.0**(-12.0/20.0); a36 = 10.0**(-36.0/20.0)
x_b2r = array.array("f", [0.0]*(2*(n1+n2)))
for i in range(n1+n2): x_b2r[2*i] = x_b2r[2*i+1] = math.sin(2*math.pi*1000.0*i/SR) * (a12 if i < n1 else a36)
yo512 = oracle.run_box("Norm", x_b2r, 2, block_size=512, overrides=[("Norm", 28, -36.0)])
yo256 = oracle.run_box("Norm", x_b2r, 2, block_size=256, overrides=[("Norm", 28, -36.0)])
for tb2 in (2.3158, 2.3159, 2.3160, 2.31605, 2.3161, 2.31615, 2.3162, 2.31625, 2.3163):
    lib.set_tau_b2(tb2)
    r5 = oracle.compare_f32(yo512[2*120*512:2*170*512], run_m(x_b2r, 512, -36.0)[2*120*512:2*170*512])
    r2 = oracle.compare_f32(yo256[2*120*512:2*170*512], run_m(x_b2r, 256, -36.0)[2*120*512:2*170*512])
    c_val = 1.0 - math.exp(-512.0/(SR*tb2))
    print(f"  tau={tb2:.5f} (c={c_val:.8f}): bs512={r5['snr_db']:6.2f}({r5['max_ulp']:4d}u) | bs256={r2['snr_db']:6.2f}({r2['max_ulp']:4d}u)")

print("\n=== 2. FULL SUITE CHECK WITH p219_cand (vDSP_biquadm p_fast + 600-hop boxcar + 3-slot FIFO + ungated CDF) ===")
lib.set_tau_b2(2.31605)
clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
for bs in (512, 256):
    snrs = []; parts = []
    for clip in clips:
        d = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
        xin = oracle.read_f32(d/"00_in.f32")
        ref = oracle.read_f32(d/"01_Norm.f32") if bs == 512 else oracle.run_box("Norm", xin, 2, block_size=bs)
        r = oracle.compare_f32(ref, run_m(xin, bs))
        snrs.append(r["snr_db"]); parts.append(f"{clip[:4]}={r['snr_db']:5.2f}")
    print(f"  bs={bs:3d}: mean={sum(snrs)/5:6.2f} dB | " + " ".join(parts))

# Check B3 rel-gate and B3 quiet-onset
a14 = 10.0**(-14.0/20.0); a54 = 10.0**(-54.0/20.0); a40 = 10.0**(-40.0/20.0)
n1 = 47*4096; n2 = 94*4096
x_rg = array.array("f", [0.0]*(2*(n1+n2)))
for i in range(n1+n2): x_rg[2*i] = x_rg[2*i+1] = math.sin(2*math.pi*1000.0*i/SR)*(a14 if i < n1 else a54)
print("  " + oracle.fmt_cmp("B3 rel-gate -14->-54", oracle.compare_f32(oracle.run_box("Norm", x_rg, 2, block_size=512), run_m(x_rg, 512))))
n_sil = 100*512; n_q = 50*512
x_on = array.array("f", [0.0]*(2*(n_sil+n_q)))
for i in range(n_sil, n_sil+n_q): x_on[2*i] = x_on[2*i+1] = math.sin(2*math.pi*1000.0*i/SR)*a40
print("  " + oracle.fmt_cmp("B3 quiet-onset -1.5dB", oracle.compare_f32(oracle.run_box("Norm", x_on, 2, block_size=512), run_m(x_on, 512))))
