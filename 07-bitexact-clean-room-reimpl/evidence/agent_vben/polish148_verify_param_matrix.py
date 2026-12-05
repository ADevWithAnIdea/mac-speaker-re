import array
import sys
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import Stage02VirtBass

def main():
    params = oracle.get_box_params("AID37_general", "VirtBass")
    rng = np.random.default_rng(77)
    xn = [f32(float(v)) for v in rng.uniform(-0.4, 0.4, 4096)]
    noise = array.array("f", [0.0] * 8192)
    for i, v in enumerate(xn): noise[2*i] = v; noise[2*i+1] = v

    for label, ov in [
        ("Stock Mon=1 (bs=512)", {}),
        ("Mon=2 p3=4 (LR4)",     {1: 2.0, 3: 4.0}),
        ("Mon=2 p3=6 (LR6 odd)", {1: 2.0, 3: 6.0}),
        ("Mon=2 p3=8 (LR8)",     {1: 2.0, 3: 8.0}),
        ("Mon=3 ALC=0 NLD=0",    {0: 0.0, 1: 3.0, 9: 0.0}),
        ("Mon=3 ALC=0 NLD=1",    {0: 0.0, 1: 3.0, 9: 1.0}),
        ("Mon=3 ALC=0 NLD=3",    {0: 0.0, 1: 3.0, 9: 3.0}),
        ("Mon=3 ALC=1 NLD=3",    {0: 1.0, 1: 3.0, 9: 3.0}),
        ("Mon=1 p5=4 p6=6",      {5: 4.0, 6: 6.0}),
        ("Mon=1 p5=6 p6=4",      {5: 6.0, 6: 4.0}),
        ("Mon=1 p5=4 p6=4",      {5: 4.0, 6: 4.0}),
        ("Mon=1 p7=+6dB p8=-6dB",{7: 6.0, 8: -6.0}),
        ("Mon=1 p13=-3dB p14=+3dB", {13: -3.0, 14: 3.0}),
    ]:
        ov_l = [("VirtBass", k, v) for k, v in ov.items()]
        ora = oracle.run_box("VirtBass", noise, block_size=512, overrides=ov_l)
        st = Stage02VirtBass.from_virtbass_params(params, overrides=ov)
        mod = st.process_interleaved(noise, block_size=512)
        print(" ", oracle.fmt_cmp(f"{label:26s}", oracle.compare_f32(ora, mod)))

if __name__ == "__main__":
    main()
