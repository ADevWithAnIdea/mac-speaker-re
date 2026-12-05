import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

amp = 1e-5
N = 4096
# 1. Check shift invariance of Tone1 Slot 1 quiet impulse at bs=8 and bs=512 for t_imp = 2048..2055!
print("=== Shift test of Tone1 Slot 1 quiet impulse (bs=8 and bs=512) ===")
for bs in [4, 8, 512]:
    hs = []
    for sh in range(8):
        imp = array.array('f', [0.0] * (N * 2))
        imp[(2048 + sh) * 2] = amp; imp[(2048 + sh) * 2 + 1] = amp
        out = oracle.run_box('Tone1', imp, in_ch=2, block_size=bs, overrides=[('Tone1', 14, 1.0)])
        h = [out[(2048 + sh + i) * 2] / amp for i in range(64)]
        hs.append(h)
    diffs = [sum(1 for k in range(64) if abs(hs[s][k] - hs[0][k]) > 1e-6) for s in range(8)]
    h0s = [f"{hs[s][0]:.7f}" for s in range(8)]
    print(f"  bs={bs:3d}: diffs vs sh=0: {diffs} | h[0]s: {h0s[:4]}")

# 2. Check if Tone1 Slot 1 quiet impulse at bs=512 is an EXACT 2nd-order biquad!
imp = array.array('f', [0.0] * (N * 2))
imp[2048 * 2] = amp; imp[2048 * 2 + 1] = amp
out = oracle.run_box('Tone1', imp, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0)])
h = [out[(2048 + i) * 2] / amp for i in range(512)]
# Fit biquad and compute residual across ALL 512 samples!
s11=s12=s22=r1=r2=0.0
for n in range(3, 200):
    x1, x2, y = -h[n-1], -h[n-2], h[n]
    s11 += x1*x1; s12 += x1*x2; s22 += x2*x2; r1 += x1*y; r2 += x2*y
det = s11*s22 - s12*s12
a1 = (s22*r1 - s12*r2)/det
a2 = (s11*r2 - s12*r1)/det
b0 = h[0]; b1 = h[1] + a1*h[0]; b2 = h[2] + a1*h[1] + a2*h[0]
# Simulate biquad
y = [0.0]*512
for n in range(512):
    x0 = 1.0 if n==0 else 0.0
    x1 = 1.0 if n==1 else 0.0
    x2 = 1.0 if n==2 else 0.0
    y[n] = b0*x0 + b1*x1 + b2*x2 - (a1*y[n-1] if n>=1 else 0.0) - (a2*y[n-2] if n>=2 else 0.0)
mx = max(abs(y[n] - h[n]) for n in range(512))
print(f"\nQuiet Slot 1 (bs=512) 2nd-order biquad fit max residual over 512 samples: {mx:.3e}")
print(f"  b = [{b0:.9f}, {b1:.9f}, {b2:.9f}]")
print(f"  a = [1.0, {a1:.9f}, {a2:.9f}]")

# Check at bs=4 too!
out4 = oracle.run_box('Tone1', imp, in_ch=2, block_size=4, overrides=[('Tone1', 14, 1.0)])
h4 = [out4[(2048 + i) * 2] / amp for i in range(512)]
s11=s12=s22=r1=r2=0.0
for n in range(3, 200):
    x1, x2, y_ = -h4[n-1], -h4[n-2], h4[n]
    s11 += x1*x1; s12 += x1*x2; s22 += x2*x2; r1 += x1*y_; r2 += x2*y_
det = s11*s22 - s12*s12
a1_4 = (s22*r1 - s12*r2)/det
a2_4 = (s11*r2 - s12*r1)/det
b0_4 = h4[0]; b1_4 = h4[1] + a1_4*h4[0]; b2_4 = h4[2] + a1_4*h4[1] + a2_4*h4[0]
print(f"Quiet Slot 1 (bs=4):   b=[{b0_4:.9f}, {b1_4:.9f}, {b2_4:.9f}] a=[1, {a1_4:.9f}, {a2_4:.9f}]")

# 3. WAIT A SECOND! Check if `bs=1` on a LOUD sine (-12 dBFS) STILL compresses!
# AND check if Tone1 Slot 1 has a *different* steady-state gain at bs=1, 4, 8, 64, 512!
fs = 48000.0; f0 = 574.7650146484375
Ns = 48000
A_s = 10.0 ** (-12.0 / 20.0)
s_in = array.array('f', [0.0] * (Ns * 2))
for i in range(Ns):
    v = A_s * math.sin(2.0 * math.pi * f0 * i / fs)
    s_in[i*2] = v; s_in[i*2+1] = v
print("\n=== Steady-state (-12 dBFS @ f0) gain across block_size ===")
for bs in [1, 2, 4, 8, 16, 64, 512]:
    o = oracle.run_box('Tone1', s_in, in_ch=2, block_size=bs, overrides=[('Tone1', 14, 1.0)])
    pin = sum(s_in[i*2]**2 for i in range(38400, 48000))
    pout = sum(o[i*2]**2 for i in range(38400, 48000))
    print(f"  bs={bs:3d}: steady gain = {10*math.log10(pout/pin):+.4f} dB")
