import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

fs = 48000.0
f0 = 574.7650146484375
Ns = 8192
A_hi = 10.0 ** (-12.0 / 20.0)
s_hi = array.array('f', [0.0] * (Ns * 2))
for i in range(2048, Ns):
    v = A_hi * math.sin(2.0 * math.pi * f0 * (i - 2048) / fs)
    s_hi[i*2] = v; s_hi[i*2+1] = v

for p618 in [0.0, 1.0]:
    print(f"=== Step sine (-12 dBFS @ f0) block_size comparison with p618={p618} ===")
    ref = oracle.run_box('Tone1', s_hi, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, p618)])
    for bs in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
        o = oracle.run_box('Tone1', s_hi, in_ch=2, block_size=bs, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, p618)])
        diffs = sum(1 for i in range(2048, Ns) if o[i*2] != ref[i*2])
        mx = max(abs(o[i*2] - ref[i*2]) for i in range(2048, Ns))
        first = next((i - 2048 for i in range(2048, Ns) if o[i*2] != ref[i*2]), None)
        print(f"  bs={bs:3d} vs 512: diffs={diffs:5d}/{Ns-2048} max={mx:.3e} first_diff=+{first}")
