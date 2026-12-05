import array
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage02_virtbass import Stage02VirtBass, design_butt_lp_f32, design_elliptic_ai_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish93_hai_fullband_tf import run_vdsp


def main():
    params = oracle.get_box_params("AID37_general", "VirtBass")
    # Impulse x[0] = 1e-25 followed by 4096 zeros (fast decay to 1e-38 in ~1000 frames!)
    N = 4096
    x = array.array("f", [0.0] * (2 * N))
    x[0] = 1e-32; x[1] = 1e-32
    for p3, fc, tag in [(4.0, 230.0, "LR4 230"), (8.0, 119.65323638916016, "LR8 119.653")]:
        for bs in [1, 8]:
            ov = {1: 2.0, 2: fc, 3: p3}
            ora = oracle.run_box("VirtBass", x, block_size=bs, overrides=[("VirtBass", k, v) for k, v in ov.items()])
            st = Stage02VirtBass.from_virtbass_params(params, overrides=ov)
            mod = st.process_interleaved(x, block_size=bs)
            r = oracle.compare_f32(ora, mod)
            print(f"  {tag:12s} bs={bs}: {oracle.fmt_cmp('', r)}")
            if not r["exact"]:
                # Print 5 frames before and after first diff!
                f0 = r["first_diff"][0] // 2
                for f in range(max(0, f0 - 2), min(N, f0 + 4)):
                    print(f"    fr={f:4d}: ora={ora[2*f]:+.8e} (0x{struct.unpack('<I',struct.pack('<f',ora[2*f]))[0]:08x}) mod={mod[2*f]:+.8e} (0x{struct.unpack('<I',struct.pack('<f',mod[2*f]))[0]:08x})")

    # ALSO TEST: Feed 100% EXACT ZEROS (all 0.0f) for 4096 frames! Is Oracle output 0.0f or ~1e-43?!
    z = array.array("f", [0.0] * 2048)
    oz = oracle.run_box("VirtBass", z, block_size=512, overrides=[("VirtBass", 1, 2.0)])
    print(f"\nAll-zero input Mon=2: max(|ora|) = {max(abs(v) for v in oz):.4e}")
    oz1 = oracle.run_box("VirtBass", z, block_size=512)
    print(f"All-zero input Mon=1: max(|ora|) = {max(abs(v) for v in oz1):.4e}")


if __name__ == "__main__":
    main()
