import array
import math
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage02_virtbass import Stage02VirtBass

def main():
    params = oracle.get_box_params("AID37_general", "VirtBass")
    xin = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:240000]
    ora = oracle.run_box("VirtBass", xin, block_size=512, overrides=[("VirtBass", 1, 2.0)])
    st = Stage02VirtBass.from_virtbass_params(params, overrides={1: 2.0})
    mod = st.process_interleaved(xin, block_size=512)

    print("=== bass_sines Mon=2 (bs=512) decay trace from frame 108000 to 116000 ===")
    for fr in range(108000, 116000, 500):
        print(f"  fr={fr:6d}: in={xin[2*fr]:+.2e} | ora={ora[2*fr]:+.8e} | mod={mod[2*fr]:+.8e} | diff={mod[2*fr]-ora[2*fr]:+.3e}")

    # Check anti-phase (Dry HP+AP only!) on bass_sines[:120k]!
    x_anti = array.array("f", [0.0] * len(xin))
    for i in range(len(xin)//2):
        x_anti[2*i] = xin[2*i]; x_anti[2*i+1] = -xin[2*i]
    ora_a = oracle.run_box("VirtBass", x_anti, block_size=512)
    st_a = Stage02VirtBass.from_virtbass_params(params)
    mod_a = st_a.process_interleaved(x_anti, block_size=512)
    print("\nDry HP+AP only (anti-phase) on bass_sines[:120k]:", oracle.fmt_cmp("", oracle.compare_f32(ora_a, mod_a)))

    # Check stock (fc=119.653, p3=8) on tiny impulses 2^-50 .. 2^-100!
    print("\n=== Stock Mon=2 (fc=119.653, p3=8) on tiny impulses 2^-50 .. 2^-90 (bs=1 and bs=8) ===")
    for bs in [1, 8]:
        for exp in [-50, -60, -70, -75, -80, -85, -90]:
            x = array.array("f", [0.0] * 64)
            x[0] = math.ldexp(1.0, exp); x[1] = x[0]
            o = oracle.run_box("VirtBass", x, block_size=bs, overrides=[("VirtBass", 1, 2.0)])
            s = Stage02VirtBass.from_virtbass_params(params, overrides={1: 2.0})
            m = s.process_interleaved(x, block_size=bs)
            r = oracle.compare_f32(o, m)
            print(f"  bs={bs} exp={exp}: {oracle.fmt_cmp('', r)}")

if __name__ == "__main__":
    main()
