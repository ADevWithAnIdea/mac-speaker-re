import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
lib = ctypes.CDLL(str(SCRATCH / "libp270_test.dylib"))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p270.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double]

def run_m(x, bs=512, p28=-18.0):
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, bs)
    lib.norm_destroy(st)
    return out

SR = 48000; dt4k = 4096.0/SR
tracks = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
loaded512 = [(t, oracle.read_f32(oracle.CAPTURES_DIR/f"{t}_v100_Poff/00_in.f32"),
                 oracle.read_f32(oracle.CAPTURES_DIR/f"{t}_v100_Poff/01_Norm.f32")) for t in tracks]
loaded256 = [(t, xin, oracle.run_box("Norm", xin, 2, block_size=256)) for t, xin, _ in loaded512]

# Synthetics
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
# Quiet onset -1.500 dB
x_qo = array.array("f", [0.0]*(2*16*4096))
a40 = 10.0**(-40.0/20.0)
for i in range(4*4096, 16*4096):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*a40
    x_qo[2*i] = x_qo[2*i+1] = s
y_sd = oracle.run_box("Norm", x_sd, 2, block_size=512)
y_rg = oracle.run_box("Norm", x_rg, 2, block_size=512)
y_up = oracle.run_box("Norm", x_up, 2, block_size=512, overrides=[("Norm", 28, -28.0)])
y_3l = oracle.run_box("Norm", x_3l, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
y_qo = oracle.run_box("Norm", x_qo, 2, block_size=512)

print("=== FINE CHECK AT bs=512 AND bs=256 + ALL 5 B3 SYNTHETICS ===")
for lbl, ws in [
    ("exp(-dt/2)=0.9582", math.exp(-dt4k/2.0)),
    ("ws=0.9600",         0.9600),
    ("ws=0.9620",         0.9620),
    ("ws=0.9640",         0.9640),
    ("exp(-dt/5)^2=.9664",math.exp(-dt4k/5.0)**2),
]:
    lib.set_p270(1, 0, 1.27, 3.18, ws)
    s5 = [oracle.compare_f32(ref, run_m(xin, 512))["snr_db"] for _, xin, ref in loaded512]
    s2 = [oracle.compare_f32(ref, run_m(xin, 256))["snr_db"] for _, xin, ref in loaded256]
    sd = oracle.compare_f32(y_sd, run_m(x_sd, 512))["snr_db"]
    rg = oracle.compare_f32(y_rg, run_m(x_rg, 512))["snr_db"]
    up = oracle.compare_f32(y_up, run_m(x_up, 512, -28.0))["snr_db"]
    l3 = oracle.compare_f32(y_3l, run_m(x_3l, 512, -14.0))["snr_db"]
    qo = oracle.compare_f32(y_qo, run_m(x_qo, 512))["snr_db"]
    print(f"  {lbl:19s} | bs512={sum(s5)/5:5.2f} (" + " ".join(f"{x:5.2f}" for x in s5) + f") | bs256={sum(s2)/5:5.2f} | sd={sd:5.2f} rg={rg:5.2f} up={up:5.2f} 3l={l3:5.2f} qo={qo:5.2f}")
