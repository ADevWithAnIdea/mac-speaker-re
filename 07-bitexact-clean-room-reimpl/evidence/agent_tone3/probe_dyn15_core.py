import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

fs = 48000.0
f0 = 574.7650146484375

# 1. Static gain curve of Tone1 Slot 1 (p618=0, bs=1 AND bs=512) at f0 = 574.765 Hz!
# Using fine 1 dB steps around threshold (-25.7483 dB) and clamp (-6 dB)!
print("=== 1. Static gain curve (p618=0, bs=1 vs bs=512) at f0=574.765 Hz (L==R) ===")
Ns = 16384
for lvl in [-32, -30, -29, -28, -27, -26, -25, -24, -22, -20, -18, -16, -15, -14, -13, -12, -8]:
    A = 10.0 ** (lvl / 20.0)
    s = array.array('f', [0.0] * (Ns * 2))
    for i in range(Ns):
        v = A * math.sin(2.0 * math.pi * f0 * i / fs)
        s[i*2] = v; s[i*2+1] = v
    o512 = oracle.run_box('Tone1', s, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])
    o1   = oracle.run_box('Tone1', s, in_ch=2, block_size=1,   overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])
    pin = sum(s[i*2]**2 for i in range(10000, Ns))
    g512 = 10*math.log10(sum(o512[i*2]**2 for i in range(10000, Ns))/pin)
    g1   = 10*math.log10(sum(o1[i*2]**2   for i in range(10000, Ns))/pin)
    print(f"  peak={lvl:+4d} (L+R_rms={lvl+3.0103:+6.2f}): bs1={g1:+8.4f} dB | bs512={g512:+8.4f} dB | diff={g512-g1:+.4f}")

# 2. Check L+R vs L-only vs DC/square wave at same RMS vs same peak!
# This tells us immediately whether detector is PEAK, |x| (mean-abs), or x^2 (RMS)!
print("\n=== 2. Detector type test (sine vs 2-tone vs L-only, all in-band at f0) ===")
# Compare sine at peak=-20 dBFS (L==R) vs L-only at peak=-14 dBFS (same L+R!)
for label, ampL, ampR in [
    ("L=R=-20dB (L+R=-14)", 10**(-20/20), 10**(-20/20)),
    ("L=-14dB, R=0 (L+R=-14)", 10**(-14/20), 0.0),
    ("L=-20dB, R=0 (L+R=-20)", 10**(-20/20), 0.0),
]:
    s = array.array('f', [0.0] * (Ns * 2))
    for i in range(Ns):
        v = math.sin(2.0 * math.pi * f0 * i / fs)
        s[i*2] = ampL * v; s[i*2+1] = ampR * v
    o512 = oracle.run_box('Tone1', s, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])
    pin = sum(s[i*2]**2 for i in range(10000, Ns))
    g512 = 10*math.log10(sum(o512[i*2]**2 for i in range(10000, Ns))/pin)
    print(f"  {label:28s}: gain={g512:+.6f} dB")

# 3. Measure EXACT sidechain BP filter response in linear region!
# Use loud tone at f_sc with peak=-16 dBFS (or adjust peak so gain is ~-2.5 dB, right in linear slope!)
print("\n=== 3. Sidechain BP selectivity (probe gain at f0 while varying f_sc at peak=-16 dBFS, bs=1, p618=0) ===")
A_loud = 10.0 ** (-16.0 / 20.0)
A_prob = 1e-4
for f_sc in [200.0, 300.0, 400.0, 500.0, 574.765, 660.0, 800.0, 1000.0, 1500.0]:
    s = array.array('f', [0.0] * (Ns * 2))
    for i in range(Ns):
        v = A_loud * math.sin(2.0 * math.pi * f_sc * i / fs)
        if abs(f_sc - f0) > 1.0:
            v += A_prob * math.sin(2.0 * math.pi * f0 * i / fs)
        s[i*2] = v; s[i*2+1] = v
    o = oracle.run_box('Tone1', s, in_ch=2, block_size=1, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])
    M = 4096; start = Ns - M
    re_o=im_o=re_i=im_i=0.0
    for k in range(M):
        win = 0.5*(1 - math.cos(2*math.pi*k/M))
        ang = 2*math.pi*f0*(start+k)/fs
        c, sn = math.cos(ang), math.sin(ang)
        re_o += win*o[(start+k)*2]*c; im_o += win*o[(start+k)*2]*sn
        re_i += win*s[(start+k)*2]*c; im_i += win*s[(start+k)*2]*sn
    gdB = 20*math.log10(math.hypot(re_o, im_o)/math.hypot(re_i, im_i))
    # Theoretical 2nd-order analog BP magnitude at f_sc for (f0, Q=1.6):
    u = f_sc / f0
    bp_db = -10*math.log10(1.0 + (1.6*(u - 1.0/u))**2)
    print(f"  f_sc={f_sc:7.2f} Hz: gain(f0)={gdB:+7.4f} dB | BP(Q=1.6)={bp_db:+6.2f} dB | implied_sc_dB={-16+bp_db:+6.2f}")
