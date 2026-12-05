import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

fs = 48000.0
f0 = 574.7650146484375

# 1. Why is Tone1 Slot 1 quiet impulse +0.118 dB?!
# Probe quiet (-100 dBFS) impulse on Tone1 Slot 1 with g = 0, -3, -6, -12, +6 dB!
N = 4096
amp = 1e-5
imp = array.array('f', [0.0] * (N * 2))
imp[2048 * 2] = amp; imp[2048 * 2 + 1] = amp

print("=== 1. Quiet (-100 dBFS) impulse of type=15 vs gain param (p26) ===")
for g_test in [0.0, -3.0, -6.0, -12.0, 6.0]:
    out = oracle.run_box('Tone1', imp, in_ch=2, block_size=512,
                         overrides=[('Tone1', 14, 1.0), ('Tone1', 26, g_test)])
    h = [out[(2048 + i) * 2] / amp for i in range(1024)]
    w = 2*math.pi*f0/fs
    re = sum(h[k]*math.cos(w*k) for k in range(1024))
    im = -sum(h[k]*math.sin(w*k) for k in range(1024))
    gdB = 20*math.log10(math.hypot(re, im))
    print(f"  g={g_test:+5.1f} dB: h[0]={h[0]:.9f}  |H(f0)|={gdB:+.6f} dB")

# Also vary threshold (p30) and ratio (p29) on quiet impulse!
print("=== 1b. Quiet impulse vs threshold (p30) and ratio (p29) ===")
for T_test in [-25.7483, -60.0, 0.0]:
    out = oracle.run_box('Tone1', imp, in_ch=2, block_size=512,
                         overrides=[('Tone1', 14, 1.0), ('Tone1', 30, T_test)])
    h = [out[(2048 + i) * 2] / amp for i in range(1024)]
    w = 2*math.pi*f0/fs
    re = sum(h[k]*math.cos(w*k) for k in range(1024))
    im = -sum(h[k]*math.sin(w*k) for k in range(1024))
    gdB = 20*math.log10(math.hypot(re, im))
    print(f"  T={T_test:+7.2f} dB: h[0]={h[0]:.9f}  |H(f0)|={gdB:+.6f} dB")

# 2. Exact steady-state gain curve vs input amplitude (mono L+R sine at f0 = 574.765 Hz)!
# Use fine 2 dB steps from -40 to -4 dBFS, measure steady-state gain!
print("\n=== 2. Steady-state gain vs input sine level (L==R at f0=574.765 Hz) ===")
Ns = 48000 # 1.0 sec (att=100ms, so 1.0s is completely settled!)
for lvl_db in [-40, -34, -30, -28, -26, -24, -22, -20, -18, -16, -14, -12, -8, -4]:
    A = 10.0 ** (lvl_db / 20.0) # peak amplitude (RMS = lvl_db - 3.0103 dBFS)
    s_in = array.array('f', [0.0] * (Ns * 2))
    for i in range(Ns):
        v = A * math.sin(2.0 * math.pi * f0 * i / fs)
        s_in[i * 2] = v; s_in[i * 2 + 1] = v
    out = oracle.run_box('Tone1', s_in, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0)])
    # Measure RMS over last 0.2s (frames 38400..48000)
    pin = sum(s_in[i*2]**2 for i in range(38400, 48000))
    pout = sum(out[i*2]**2 for i in range(38400, 48000))
    gdB = 10*math.log10(pout / pin)
    rms_in = 10*math.log10(pin / (48000 - 38400))
    print(f"  peak={lvl_db:+4d} dBFS (rms={rms_in:+6.2f}, L+R_rms={rms_in+6.02:+6.2f}): gain={gdB:+8.4f} dB")

# 3. Sidechain selectivity: put a LOUD sine at f_sc != f0 (e.g. 100 Hz, 287 Hz, 575 Hz, 1150 Hz, 4000 Hz)
# and a QUIET probe sine at f0 = 574.765 Hz (or measure gain at f_sc + quiet f0)!
print("\n=== 3. Sidechain frequency response (loud -12 dBFS tone at f_sc + quiet -60 dBFS probe at f0) ===")
Ns2 = 32768
A_loud = 10.0 ** (-12.0 / 20.0)
A_prob = 10.0 ** (-60.0 / 20.0)
for f_sc in [100.0, 200.0, 350.0, 450.0, 574.765, 700.0, 900.0, 1500.0, 4000.0]:
    s_in = array.array('f', [0.0] * (Ns2 * 2))
    for i in range(Ns2):
        v = A_loud * math.sin(2.0 * math.pi * f_sc * i / fs)
        if abs(f_sc - f0) > 1.0:
            v += A_prob * math.sin(2.0 * math.pi * f0 * i / fs)
        s_in[i * 2] = v; s_in[i * 2 + 1] = v
    out = oracle.run_box('Tone1', s_in, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0)])
    # Extract probe component at f0 via synchronous demod over last 8192 samples!
    # Wait: use exact integer cycles of f0 or Hann window!
    M = 8192
    start = Ns2 - M
    re_o = im_o = re_i = im_i = 0.0
    for k in range(M):
        win = 0.5 * (1.0 - math.cos(2.0 * math.pi * k / M))
        ang = 2.0 * math.pi * f0 * (start + k) / fs
        c, s = math.cos(ang), math.sin(ang)
        re_o += win * out[(start + k) * 2] * c
        im_o += win * out[(start + k) * 2] * s
        re_i += win * s_in[(start + k) * 2] * c
        im_i += win * s_in[(start + k) * 2] * s
    gdB = 20*math.log10(math.hypot(re_o, im_o) / math.hypot(re_i, im_i))
    print(f"  f_sc={f_sc:7.2f} Hz: gain(f0)={gdB:+8.4f} dB")
