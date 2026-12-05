import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

fs = 48000.0; f0 = 574.7650146484375

# 1. Check step sizes at g = -12.0 dB vs g = -6.0 dB (bs=1, p618=0)!
print("=== 1. Fine 0.5 dB sweep at g=-12 dB (p26=-12, bs=1, p618=0) ===")
Ns = 16384
for step in range(-27*2, -19*2 + 1):
    lvl = step * 0.5
    A = 10.0 ** (lvl / 20.0)
    s = array.array('f', [0.0] * (Ns * 2))
    for i in range(Ns):
        v = A * math.sin(2.0 * math.pi * f0 * i / fs)
        s[i*2] = v; s[i*2+1] = v
    o1 = oracle.run_box('Tone1', s, in_ch=2, block_size=1, overrides=[('Tone1', 14, 1.0), ('Tone1', 26, -12.0), ('Tone1', 618, 0.0)])
    pin = sum(s[i*2]**2 for i in range(10000, Ns))
    g1 = 10*math.log10(sum(o1[i*2]**2 for i in range(10000, Ns))/pin)
    print(f"  lvl={lvl:+6.2f}: bs1(g=-12)={g1:+8.4f} dB")

# 2. Check THD / waveform modulation at steady state (-18 dBFS, bs=1 vs bs=512, p618=0 vs p618=1)!
print("\n=== 2. Check harmonics / ripple at steady state (-18 dBFS @ f0) ===")
A = 10.0 ** (-18.0 / 20.0)
s = array.array('f', [0.0] * (Ns * 2))
for i in range(Ns):
    v = A * math.sin(2.0 * math.pi * f0 * i / fs)
    s[i*2] = v; s[i*2+1] = v
for name, bs, p618 in [("bs1_noAR", 1, 0.0), ("bs512_noAR", 512, 0.0), ("bs512_AR", 512, 1.0)]:
    o = oracle.run_box('Tone1', s, in_ch=2, block_size=bs, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, p618)])
    # Measure fundamental, 2nd, 3rd harmonic via Hann-windowed DFT on last 8192 samples
    M = 8192; start = Ns - M
    h_amps = []
    for hm in [1, 2, 3]:
        re = im = 0.0
        for k in range(M):
            win = 0.5*(1 - math.cos(2*math.pi*k/M))
            ang = 2*math.pi*(hm*f0)*(start+k)/fs
            re += win*o[(start+k)*2]*math.cos(ang)
            im += win*o[(start+k)*2]*math.sin(ang)
        h_amps.append(20*math.log10(math.hypot(re, im) + 1e-30))
    print(f"  {name:12s}: H1={h_amps[0]:+7.2f}  H2-H1={h_amps[1]-h_amps[0]:+7.2f} dB  H3-H1={h_amps[2]-h_amps[0]:+7.2f} dB")

# 3. Measure EXACT transfer function of Tone1 Slot 1 when saturated (-6 dB) at bs=512!
# Compare against static peaking EQ (type=1, g=-6 dB, f0=574.765, Q=1.6)!
# Wait: use a LOUD tone at 574.765 Hz (-8 dBFS) + quiet probe at f_p (well separated from 574.765!)
print("\n=== 3. Saturated (-6 dB) transfer function vs static type=1 peaking (-6 dB) ===")
A_sat = 10.0 ** (-8.0 / 20.0)
A_p = 1e-3
for fp in [100.0, 250.0, 400.0, 500.0, 700.0, 1000.0, 2000.0, 5000.0]:
    s = array.array('f', [0.0] * (Ns * 2))
    for i in range(Ns):
        v = A_sat * math.sin(2*math.pi*f0*i/fs) + A_p * math.sin(2*math.pi*fp*i/fs)
        s[i*2] = v; s[i*2+1] = v
    o_dyn = oracle.run_box('Tone1', s, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])
    # Compare with static type=1 peaking on Tone1 Slot 1 (override type p25=1.0)!
    o_sta = oracle.run_box('Tone1', s, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0), ('Tone1', 25, 1.0)])
    M = 8192; start = Ns - M
    def meas(arr):
        re = im = 0.0
        for k in range(M):
            win = 0.5*(1 - math.cos(2*math.pi*k/M))
            ang = 2*math.pi*fp*(start+k)/fs
            re += win*arr[(start+k)*2]*math.cos(ang)
            im += win*arr[(start+k)*2]*math.sin(ang)
        return 20*math.log10(math.hypot(re, im) + 1e-30)
    gi = meas(s)
    gd = meas(o_dyn) - gi
    gs = meas(o_sta) - gi
    print(f"  fp={fp:6.1f} Hz: dyn_sat={gd:+7.3f} dB | static_pk(-6dB)={gs:+7.3f} dB | diff={gd-gs:+.3f} dB")
