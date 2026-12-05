import array
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage02_virtbass import Stage02VirtBass

def main():
    params = oracle.get_box_params("AID37_general", "VirtBass")
    N = 1024
    print("=== Sweep x[0] = 1e-28 .. 1e-36 on Stock Mon=2 (bs=1 and bs=8) to see EXACT first-diff value! ===")
    for bs in [1, 8]:
        print(f"\n--- bs = {bs} ---")
        for p in [-28, -29, -30, -31, -32, -33, -34, -35, -36]:
            x = array.array("f", [0.0] * (2 * N))
            x[0] = 10.0**p; x[1] = 10.0**p
            ora = oracle.run_box("VirtBass", x, block_size=bs, overrides=[("VirtBass", 1, 2.0)])
            st = Stage02VirtBass.from_virtbass_params(params, overrides={1: 2.0})
            mod = st.process_interleaved(x, block_size=bs)
            r = oracle.compare_f32(ora, mod)
            if r["exact"]:
                print(f"  x[0]=1e{p}: BYTE-EXACT (0/{2*N})")
            else:
                idx, vo, vm, ho, hm = r["first_diff"]
                print(f"  x[0]=1e{p}: first_fr={idx//2:4d} ora={vo:+.6e} ({ho}) mod={vm:+.6e} ({hm}) diffs={r['diffs']}")

if __name__ == "__main__":
    main()
