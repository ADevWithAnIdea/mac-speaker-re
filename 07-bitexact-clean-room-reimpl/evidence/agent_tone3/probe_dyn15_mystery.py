import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

fs = 48000.0
N = 4096
amp = 1e-5
imp = array.array('f', [0.0] * (N * 2))
imp[2048 * 2] = amp; imp[2048 * 2 + 1] = amp

# 1. Disable BOTH Slot 0 and Slot 1: is output exact identity?
out_none = oracle.run_box('Tone1', imp, in_ch=2, block_size=512,
                          overrides=[('Tone1', 14, 1.0), ('Tone1', 24, 1.0)])
print("Both disabled h[0..3]:", [out_none[(2048+i)*2]/amp for i in range(4)])

# 2. Vary f0 and Q on Tone1 Slot 1 at quiet -100 dBFS!
print("=== Quiet impulse of type=15 vs f0, Q, state ===")
for f0, Q, st in [(574.765, 1.6, 7), (574.765, 1.6, 3), (1000.0, 1.6, 7), (574.765, 4.0, 7), (2000.0, 0.7, 7)]:
    out = oracle.run_box('Tone1', imp, in_ch=2, block_size=512,
                         overrides=[('Tone1', 14, 1.0), ('Tone1', 24, float(st)), ('Tone1', 27, f0), ('Tone1', 28, Q)])
    h = [out[(2048 + i) * 2] / amp for i in range(1024)]
    w = 2*math.pi*f0/fs
    re = sum(h[k]*math.cos(w*k) for k in range(1024))
    im = -sum(h[k]*math.sin(w*k) for k in range(1024))
    gdB = 20*math.log10(math.hypot(re, im))
    print(f"  f0={f0:7.2f} Q={Q:.1f} st={st}: h[0]={h[0]:.9f} |H(f0)|={gdB:+.6f} dB")

# 3. Check exact biquad coeffs of that quiet impulse at f0=574.765, Q=1.6!
out_q = oracle.run_box('Tone1', imp, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0)])
hq = [out_q[(2048 + i) * 2] / amp for i in range(512)]
# Fit 2nd-order a1, a2 from hq[3..100]
s11=s12=s22=r1=r2=0.0
for n in range(3, 150):
    x1, x2, y = -hq[n-1], -hq[n-2], hq[n]
    s11 += x1*x1; s12 += x1*x2; s22 += x2*x2; r1 += x1*y; r2 += x2*y
det = s11*s22 - s12*s12
a1 = (s22*r1 - s12*r2)/det
a2 = (s11*r2 - s12*r1)/det
b0 = hq[0]
b1 = hq[1] + a1*hq[0]
b2 = hq[2] + a1*hq[1] + a2*hq[0]
print(f"Quiet Slot 1 fitted biquad: b=[{b0:.9f}, {b1:.9f}, {b2:.9f}] a=[1, {a1:.9f}, {a2:.9f}]")
# Compare with design_peaking(574.765, 1.6, g=+0.1178) and with pure bandpass!
w0 = 2*math.pi*574.7650146484375/fs
sig = w0 / (2*1.6)
print(f"For g=0 poles: a1={-2*math.exp(-sig)*math.cos(math.sqrt(w0*w0-sig*sig)):.9f} a2={math.exp(-2*sig):.9f}")
# Check RBJ poles at f0=574.765, Q=1.6!
al = math.sin(w0)/(2*1.6)
print(f"RBJ g=0 poles: a1={-2*math.cos(w0)/(1+al):.9f} a2={(1-al)/(1+al):.9f}")

# 4. Check Tone1 Slot 1 step sine at -12 dBFS: inspect block-by-block gain trajectory (every 512 samples)
# for bs=512 AND bs=64 AND bs=1!
Ns = 12288
A_s = 10.0 ** (-12.0 / 20.0)
s_in = array.array('f', [0.0] * (Ns * 2))
for i in range(2048, Ns):
    v = A_s * math.sin(2.0 * math.pi * 574.7650146484375 * (i - 2048) / fs)
    s_in[i * 2] = v; s_in[i * 2 + 1] = v
o512 = oracle.run_box('Tone1', s_in, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0)])
o64  = oracle.run_box('Tone1', s_in, in_ch=2, block_size=64,  overrides=[('Tone1', 14, 1.0)])
o1   = oracle.run_box('Tone1', s_in, in_ch=2, block_size=1,   overrides=[('Tone1', 14, 1.0)])

print("\n=== Step sine (-12 dBFS @ 574.765 Hz) gain trajectory ===")
# First check first sample where o64 differs from o512!
for i in range(2048, Ns):
    if o64[i*2] != o512[i*2]:
        print(f"First diff o64 vs o512 at frame {i} (offset +{i-2048}): o512={o512[i*2]:.8f} o64={o64[i*2]:.8f}")
        break
for i in range(2048, Ns):
    if o1[i*2] != o512[i*2]:
        print(f"First diff o1  vs o512 at frame {i} (offset +{i-2048}): o512={o512[i*2]:.8f} o1={o1[i*2]:.8f}")
        break
for blk in range(4, 24):
    s = blk * 512; e = s + 512
    pin = sum(s_in[i*2]**2 for i in range(s, e))
    g512 = 10*math.log10(sum(o512[i*2]**2 for i in range(s, e))/pin)
    g64  = 10*math.log10(sum(o64[i*2]**2  for i in range(s, e))/pin)
    g1   = 10*math.log10(sum(o1[i*2]**2   for i in range(s, e))/pin)
    print(f"  blk {blk:2d} (t={s-2048:5d}..{e-2048:5d}): bs512={g512:+7.4f} dB  bs64={g64:+7.4f} dB  bs1={g1:+7.4f} dB")
