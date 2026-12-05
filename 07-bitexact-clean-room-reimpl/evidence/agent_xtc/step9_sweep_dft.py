"""Step 9: Sweep vDSP FFT/DFT APIs, sizes, offsets against Mix=0% delta[10] AND delta[0]!"""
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
    str(SCRATCH / "sweep_dft.c"), "-framework", "Accelerate",
    "-o", str(SCRATCH / "libsweep_dft.dylib")
], check=True)

lib = ctypes.CDLL(str(SCRATCH / "libsweep_dft.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.sweep_dft_match.argtypes = [_fp, ctypes.c_size_t, ctypes.c_size_t]

def ptr(a):
    return (ctypes.c_float * len(a)).from_buffer(a)

N = 12288
imp = array.array("f", [0.0]) * (N * 2)
imp[10240 * 2] = 1.0

for delay, gd_pct in [(0, 0.0), (10, 10.48)]:
    out = oracle.run_box("XTC", imp, in_ch=2, block_size=512,
                         overrides=[("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 14, gd_pct)])
    L, R = oracle.deinterleave(out, 2)
    ref512 = array.array("f", L[10240:10240+512])
    print(f"\n=== Delay={delay} (gd_pct={gd_pct}) ===")
    print(f"  Oracle ref512[0..4] = {[f'{ref512[i]:+.9e}' for i in range(5)]}, [{delay}]={ref512[delay]:.9f}")
    nz_cnt = sum(1 for v in ref512 if v != 0.0)
    print(f"  Oracle nz_cnt={nz_cnt}/512")
    for nfft in [512, 640, 768, 960, 1024, 1280, 1536, 2048]:
        lib.sweep_dft_match(ptr(ref512), delay, nfft)
