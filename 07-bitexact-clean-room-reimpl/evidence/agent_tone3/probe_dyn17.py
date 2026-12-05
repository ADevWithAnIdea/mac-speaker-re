import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

# Solo Tone2 Slot 8 (type=17 dynamic low-shelf: g=18, f0=400, f1=4.20902, R=2.5, T=-14.6952, Aux morphs g/f0!)
# Disable all other Tone2 slots (s != 8)
other_off = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 8]
fs = 48000.0
N = 4096
amp = 1e-5
imp = array.array('f', [0.0] * (N * 2))
imp[2048 * 2] = amp; imp[2048 * 2 + 1] = amp

print("=== 1. Tone2 Slot 8 (type=17) quiet (-100 dBFS) impulse across mvsc ===")
for v in [0.0, 0.25, 0.44221925735473633, 0.5, 0.75, 1.0]:
    out = oracle.run_box('Tone2', imp, in_ch=2, block_size=512, overrides=other_off + [('Tone2', 3, v)])
    h = [out[(2048 + i) * 2] / amp for i in range(2048)]
    # Measure gain at DC (sum h), 40 Hz, 100 Hz, 200 Hz, 400 Hz, 1000 Hz, 10000 Hz
    def g_at(f):
        w = 2*math.pi*f/fs
        re = sum(h[k]*math.cos(w*k) for k in range(2048))
        im = -sum(h[k]*math.sin(w*k) for k in range(2048))
        return 20*math.log10(math.hypot(re, im))
    print(f"  mvsc={v:.4f}: h[0]={h[0]:.8f} | 40Hz={g_at(40):+6.2f} 100Hz={g_at(100):+6.2f} 200Hz={g_at(200):+6.2f} 400Hz={g_at(400):+6.2f} 1kHz={g_at(1000):+6.2f} 10kHz={g_at(10000):+6.2f}")

# 2. Check quiet impulse of Slot 8 at mvsc=1.0 across bs=1 vs bs=512!
out1 = oracle.run_box('Tone2', imp, in_ch=2, block_size=1, overrides=other_off + [('Tone2', 3, 1.0)])
out512 = oracle.run_box('Tone2', imp, in_ch=2, block_size=512, overrides=other_off + [('Tone2', 3, 1.0)])
h1 = [out1[(2048+i)*2]/amp for i in range(64)]
h512 = [out512[(2048+i)*2]/amp for i in range(64)]
print(f"\nSlot 8 quiet bs=1 vs bs=512: h1[0]={h1[0]:.9f} h512[0]={h512[0]:.9f} max_diff={max(abs(a-b) for a,b in zip(h1,h512)):.3e}")

# 3. Check steady-state gain of Slot 8 at mvsc=1.0 (g=3.5 dB, f0=360 Hz) AND mvsc=0.5 (~7.4 dB)
# vs input sine level at 100 Hz (L==R, L only, L==-R)!
print("\n=== 3. Tone2 Slot 8 (type=17) steady-state gain at 100 Hz (mvsc=0.5, T=-14.70, R=2.5) ===")
Ns = 24000
for lvl_db in [-40, -24, -20, -18, -16, -14, -12, -10, -8, -4]:
    A = 10.0 ** (lvl_db / 20.0)
    s_in = array.array('f', [0.0] * (Ns * 2))
    for i in range(Ns):
        v = A * math.sin(2.0 * math.pi * 100.0 * i / fs)
        s_in[i*2] = v; s_in[i*2+1] = v
    out = oracle.run_box('Tone2', s_in, in_ch=2, block_size=512, overrides=other_off + [('Tone2', 3, 0.5)])
    pin = sum(s_in[i*2]**2 for i in range(16000, 24000))
    pout = sum(out[i*2]**2 for i in range(16000, 24000))
    print(f"  peak={lvl_db:+4d} dBFS: gain(100Hz)={10*math.log10(pout/pin):+7.4f} dB")

# Check L==-R at -8 dBFS!
s_anti = array.array('f', [0.0] * (Ns * 2))
A = 10.0 ** (-8.0 / 20.0)
for i in range(Ns):
    v = A * math.sin(2.0 * math.pi * 100.0 * i / fs)
    s_anti[i*2] = v; s_anti[i*2+1] = -v
out_a = oracle.run_box('Tone2', s_anti, in_ch=2, block_size=512, overrides=other_off + [('Tone2', 3, 0.5)])
pin = sum(s_anti[i*2]**2 for i in range(16000, 24000))
pout = sum(out_a[i*2]**2 for i in range(16000, 24000))
print(f"  L==-R at -8 dBFS: gain(100Hz)={10*math.log10(pout/pin):+7.4f} dB")
