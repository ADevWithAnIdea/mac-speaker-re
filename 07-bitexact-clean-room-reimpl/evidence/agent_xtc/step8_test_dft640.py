"""Step 8: Test vDSP_DFT_zrop (N=640) on Mix=0% delta[10] AND real audio!"""
import array
import ctypes
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")
subprocess.run([
    "clang", "-O2", "-fPIC", "-shared",
    str(SCRATCH / "test_dft640.c"), "-framework", "Accelerate",
    "-o", str(SCRATCH / "libtest_dft640.dylib")
], check=True)

lib = ctypes.CDLL(str(SCRATCH / "libtest_dft640.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_dft640_delta.argtypes = [_fp, ctypes.c_size_t, ctypes.c_int]
lib.run_xtc_dft640.argtypes = [_fp, _fp, _fp, _fp, ctypes.c_size_t, ctypes.c_size_t, _fp, _fp, ctypes.c_size_t, ctypes.c_int]

def ptr(a):
    return (ctypes.c_float * len(a)).from_buffer(a)

# 1. Test Mix=0% (h = delta[10])
N = 12288
imp = array.array("f", [0.0]) * (N * 2)
imp[10240 * 2] = 1.0
out_mix0 = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=[("XTC", 18, 0.0), ("XTC", 20, 0.0)])
L0, R0 = oracle.deinterleave(out_mix0, 2)
ref512 = L0[10240:10240+512]
print(f"Oracle Mix=0% first 5: {[f'{ref512[i]:+.9e}' for i in range(5)]}, [10]={ref512[10]:.9f}")

print("\n=== vDSP_DFT N=640 vs Oracle Mix=0% (delta[10]) ===")
for v in range(16):
    pred = array.array("f", [0.0]) * 512
    lib.test_dft640_delta(ptr(pred), 0, v)
    c = oracle.compare_f32(ref512, pred)
    print(f"  var={v:2d} (zop={v&1}, sc={(v>>1)&3}, zvmul={(v>>3)&1}): exact={c['exact']} diffs={c['diffs']:3d}/512 max_ulp={c['max_ulp']:9d} max_abs={c['max_abs']:.2e} p0={pred[0]:+.9e}")

# 2. Test on default XTC steady state (system_sounds [10240..20479])!
out_def = oracle.run_box("XTC", imp, in_ch=2, block_size=512)
LL, RL = oracle.deinterleave(out_def, 2)
h_same = array.array("f", LL[10240:10240+96])
h_cross = array.array("f", RL[10240:10240+96])

sys_in_path = oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "03_Tone1.f32"
x_full = oracle.read_f32(sys_in_path)[:20480 * 2]
xL, xR = oracle.deinterleave(x_full, 2)
y_ref = oracle.run_box("XTC", x_full, in_ch=2, block_size=512)
y_ref_L, y_ref_R = oracle.deinterleave(y_ref, 2)

print("\n=== vDSP_DFT_zrop N=640 on system_sounds [10240..20479] (bs=512) ===")
for mode in range(16):
    sL = array.array("f", [0.0]) * 20480
    sR = array.array("f", [0.0]) * 20480
    lib.run_xtc_dft640(ptr(xL), ptr(xR), ptr(sL), ptr(sR), 20480, 512, ptr(h_same), ptr(h_cross), 96, mode)
    cL = oracle.compare_f32(y_ref_L[10240:], sL[10240:])
    cR = oracle.compare_f32(y_ref_R[10240:], sR[10240:])
    print(f"  mode={mode:2d} (addF={mode&1}, sc={(mode>>1)&3}, zvmul={(mode>>3)&1}): L diffs={cL['diffs']:5d}/10240 ulp={cL['max_ulp']:5d} SNR={cL['snr_db']:.2f} dB | R diffs={cR['diffs']:5d} ulp={cR['max_ulp']:5d}")
