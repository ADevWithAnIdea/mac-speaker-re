import array
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage02_virtbass import Stage02VirtBass

def main():
    params = oracle.get_box_params("AID37_general", "VirtBass")
    N = 520
    for sgn in [+1.0, -1.0]:
        for exp in [-34, -32]:
            x = array.array("f", [0.0] * (2 * N))
            x[0] = sgn * (10.0**exp); x[1] = x[0]
            ov = {1: 2.0, 2: 230.0, 3: 4.0}
            ora = oracle.run_box("VirtBass", x, block_size=1, overrides=[("VirtBass",k,v) for k,v in ov.items()])
            st = Stage02VirtBass.from_virtbass_params(params, overrides=ov)
            mod = st.process_interleaved(x, block_size=1)
            r = oracle.compare_f32(ora, mod)
            idx, vo, vm, ho, hm = r["first_diff"]
            print(f"  sgn={sgn:+.0f} 1e{exp}: first_fr={idx//2:4d} ora={vo:+.8e} ({ho}) mod={vm:+.8e} ({hm}) (mod-ora={vm-vo:+.3e})")

    # ALSO TEST: Compare ora(+x) vs -ora(-x)!! Is Oracle strictly odd-symmetric on subnormals?!
    xp = array.array("f", [0.0] * (2 * N)); xp[0] = 1e-32; xp[1] = 1e-32
    xm = array.array("f", [0.0] * (2 * N)); xm[0] = -1e-32; xm[1] = -1e-32
    ov_l = [("VirtBass",1,2.0),("VirtBass",2,230.0),("VirtBass",3,4.0)]
    op = oracle.run_box("VirtBass", xp, block_size=1, overrides=ov_l)
    om = oracle.run_box("VirtBass", xm, block_size=1, overrides=ov_l)
    om_neg = array.array("f", [-v for v in om])
    print("  Symmetry check ora(+1e-32) vs -ora(-1e-32):", oracle.fmt_cmp("", oracle.compare_f32(op, om_neg)))

    # ALSO TEST: Feed a tiny non-zero sample x[0] = 1e-30 (NORMAL) followed by zeros, and compare with Stage02 for N=2000!
    # Wait: if ora(+x) != -ora(-x), then Oracle injects a non-symmetric anti-denormal DC offset ONLY when signal is nonzero!
    # Let's also check ALL-ZERO input with Monitor=1 vs 2 vs 3 after 1 sample of 1.0 then 20000 zeros!
    N2 = 8192
    xp2 = array.array("f", [0.0] * (2 * N2)); xp2[0] = 1e-25; xp2[1] = 1e-25
    xm2 = array.array("f", [0.0] * (2 * N2)); xm2[0] = -1e-25; xm2[1] = -1e-25
    op2 = oracle.run_box("VirtBass", xp2, block_size=512, overrides=ov_l)
    om2 = oracle.run_box("VirtBass", xm2, block_size=512, overrides=ov_l)
    om2_neg = array.array("f", [-v for v in om2])
    print("  Symmetry check ora(+1e-25) vs -ora(-1e-25) (N=8192, bs=512):", oracle.fmt_cmp("", oracle.compare_f32(op2, om2_neg)))
    print(f"  Tail fr=8000: op2={op2[2*8000]:+.6e} om2={om2[2*8000]:+.6e}")

if __name__ == "__main__":
    main()
