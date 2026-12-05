"""Step 6: Test exact 1024-pt vDSP_fft_zrip overlap-save convolver against XTC steady-state output."""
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
    str(SCRATCH / "test_ols.c"), "-framework", "Accelerate",
    "-o", str(SCRATCH / "libtest_ols.dylib")
], check=True)

lib = ctypes.CDLL(str(SCRATCH / "libtest_ols.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_xtc_ols_1024.argtypes = [
    _fp, _fp, _fp, _fp,
    ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
    _fp, _fp, ctypes.c_size_t, ctypes.c_int,
]

def ptr(a):
    return (ctypes.c_float * len(a)).from_buffer(a)

# Extract impulse at 10240 (fully settled steady state)
N_imp = 12288
imp = array.array("f", [0.0]) * (N_imp * 2)
imp[10240 * 2] = 1.0
out_imp = oracle.run_box("XTC", imp, in_ch=2, block_size=512)
LL, RL = oracle.deinterleave(out_imp, 2)
h_same_96 = array.array("f", LL[10240:10240+96])
h_cross_96 = array.array("f", RL[10240:10240+96])
h_same_512 = array.array("f", LL[10240:10240+512])
h_cross_512 = array.array("f", RL[10240:10240+512])

# Load system_sounds
sys_in_path = oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "03_Tone1.f32"
x_full = oracle.read_f32(sys_in_path)[:20480 * 2]
xL, xR = oracle.deinterleave(x_full, 2)
y_ref = oracle.run_box("XTC", x_full, in_ch=2, block_size=512)
y_ref_L, y_ref_R = oracle.deinterleave(y_ref, 2)

print("=== Testing 1024-pt OLS variants on impulse at 10240 (lags 0..511) AND system_sounds [10240..20479] ===")
impL = array.array("f", [0.0]) * N_imp
impR = array.array("f", [0.0]) * N_imp
impL[10240] = 1.0

for h_name, hs, hc in [("h96", h_same_96, h_cross_96), ("h512", h_same_512, h_cross_512)]:
    for pad_front in [0, 1]:
        for mode in [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 20, 21]:
            oL = array.array("f", [0.0]) * N_imp
            oR = array.array("f", [0.0]) * N_imp
            lib.test_xtc_ols_1024(ptr(impL), ptr(impR), ptr(oL), ptr(oR), N_imp, 512, 640, pad_front, ptr(hs), ptr(hc), len(hs), mode)
            ciL = oracle.compare_f32(LL[10240:10240+512], oL[10240:10240+512])
            ciR = oracle.compare_f32(RL[10240:10240+512], oR[10240:10240+512])
            if ciL["max_abs"] < 1e-5:
                # Also test on system_sounds!
                sL = array.array("f", [0.0]) * 20480
                sR = array.array("f", [0.0]) * 20480
                lib.test_xtc_ols_1024(ptr(xL), ptr(xR), ptr(sL), ptr(sR), 20480, 512, 640, pad_front, ptr(hs), ptr(hc), len(hs), mode)
                csL = oracle.compare_f32(y_ref_L[10240:], sL[10240:])
                csR = oracle.compare_f32(y_ref_R[10240:], sR[10240:])
                print(f"  {h_name:4s} padF={pad_front} mode={mode:2d} | impL diffs={ciL['diffs']:3d} ulp={ciL['max_ulp']:6d} abs={ciL['max_abs']:.2e} | sysL diffs={csL['diffs']:5d}/10240 ulp={csL['max_ulp']:5d} SNR={csL['snr_db']:.2f} dB | sysR diffs={csR['diffs']:5d} ulp={csR['max_ulp']:5d}")
