import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

fs = 48000.0; f0 = 574.7650146484375
Ns = 16384
print("=== Fine 0.25 dB sweep of Tone1 Slot 1 (p618=0, bs=1 and bs=512) from -28 to -12 dBFS ===")
for step in range(-28*2, -11*2 + 1):
    lvl = step * 0.5
    A = 10.0 ** (lvl / 20.0)
    s = array.array('f', [0.0] * (Ns * 2))
    for i in range(Ns):
        v = A * math.sin(2.0 * math.pi * f0 * i / fs)
        s[i*2] = v; s[i*2+1] = v
    o1   = oracle.run_box('Tone1', s, in_ch=2, block_size=1,   overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])
    o512 = oracle.run_box('Tone1', s, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])
    pin = sum(s[i*2]**2 for i in range(10000, Ns))
    g1   = 10*math.log10(sum(o1[i*2]**2   for i in range(10000, Ns))/pin)
    g512 = 10*math.log10(sum(o512[i*2]**2 for i in range(10000, Ns))/pin)
    print(f"  lvl={lvl:+6.2f}: bs1={g1:+8.4f}  bs512={g512:+8.4f}")
