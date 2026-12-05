import array
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32, design_elliptic_ai_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish93_hai_fullband_tf import run_vdsp


def scale_sec(s, sc): return (f32(s[0]*sc), f32(s[1]*sc), f32(s[2]*sc), s[3], s[4])


def main():
    N = 220
    mono = array.array("f", [0.0] * N); mono[0] = f32(1e-34)
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    lp4_k4 = [scale_sec(lp4[0], 16.0), scale_sec(lp4[1], 1.0/16.0)]

    y0_a = run_vdsp([lp4[0]], mono, 1)
    y0_b = run_vdsp([lp4_k4[0]], mono, 1)
    y1_a = run_vdsp(lp4, mono, 1)
    y1_b = run_vdsp(lp4_k4, mono, 1)

    print("=== First difference between lp_k=0 and lp_k=+4 in lp[0] (scaled by 16) ===")
    for f in range(N):
        if f32(y0_a[f] * 16.0) != y0_b[f]:
            print(f"  lp[0] first diff at fr={f}: 16*y0_a={f32(y0_a[f]*16.0):+.8e} y0_b={y0_b[f]:+.8e} (y0_a={y0_a[f]:+.8e})")
            break
    print("=== First 10 differences between lp_k=0 and lp_k=+4 in lp[1] ===")
    cnt = 0
    for f in range(N):
        if y1_a[f] != y1_b[f]:
            print(f"  lp[1] diff at fr={f}: y1_a={y1_a[f]:+.8e} (0x{struct.unpack('<I',struct.pack('<f',y1_a[f]))[0]:08x}) y1_b={y1_b[f]:+.8e} (0x{struct.unpack('<I',struct.pack('<f',y1_b[f]))[0]:08x}) | y0_a={y0_a[f]:+.4e}")
            cnt += 1
            if cnt >= 10: break


if __name__ == "__main__":
    main()
