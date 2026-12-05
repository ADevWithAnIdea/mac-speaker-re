import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

fs = 48000.0
f0 = 574.7650146484375

# 1. Quiet impulse (-100 dBFS) at t=2048 across bs = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512!
N = 4096
amp = 1e-5
imp = array.array('f', [0.0] * (N * 2))
imp[2048 * 2] = amp; imp[2048 * 2 + 1] = amp

print("=== Quiet impulse of Tone1 Slot 1 across block_size ===")
for bs in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
    out = oracle.run_box('Tone1', imp, in_ch=2, block_size=bs, overrides=[('Tone1', 14, 1.0)])
    h = [out[(2048 + i) * 2] / amp for i in range(1024)]
    w = 2*math.pi*f0/fs
    re = sum(h[k]*math.cos(w*k) for k in range(1024))
    im = -sum(h[k]*math.sin(w*k) for k in range(1024))
    gdB = 20*math.log10(math.hypot(re, im))
    print(f"  bs={bs:3d}: h[0]={h[0]:.9f}  h[1]={h[1]:+.9f}  |H(f0)|={gdB:+.6f} dB")

# 2. Check attack/release time constants:
# Put a step sine (-12 dBFS @ 574.765 Hz) for 24000 samples (t=2048..26048), then drop to -60 dBFS probe!
# Wait: measure BOTH attack (at att=100ms AND att=50ms) and release (at rel=200ms AND rel=100ms)
# AND check if enable attack/release (p618 = 0) turns off smoothing!
Ns = 48000
A_hi = 10.0 ** (-12.0 / 20.0)
A_lo = 10.0 ** (-60.0 / 20.0)
sig = array.array('f', [0.0] * (Ns * 2))
for i in range(2048, 22528):
    v = A_hi * math.sin(2.0 * math.pi * f0 * i / fs)
    sig[i*2] = v; sig[i*2+1] = v
for i in range(22528, Ns):
    v = A_lo * math.sin(2.0 * math.pi * f0 * i / fs)
    sig[i*2] = v; sig[i*2+1] = v

o_def = oracle.run_box('Tone1', sig, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0)])
o_noar = oracle.run_box('Tone1', sig, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])
o_fast = oracle.run_box('Tone1', sig, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0), ('Tone1', 616, 10.0), ('Tone1', 617, 20.0)])

print("\n=== Attack & Release trajectory (bs=512, step ON at blk 4, OFF at blk 44) ===")
for blk in [4, 5, 6, 7, 8, 10, 14, 20, 42, 44, 45, 46, 47, 48, 50, 54, 60, 70, 85]:
    s = blk * 512; e = s + 512
    pin = sum(sig[i*2]**2 for i in range(s, e))
    gd = 10*math.log10(sum(o_def[i*2]**2 for i in range(s, e))/pin)
    gn = 10*math.log10(sum(o_noar[i*2]**2 for i in range(s, e))/pin)
    gf = 10*math.log10(sum(o_fast[i*2]**2 for i in range(s, e))/pin)
    print(f"  blk {blk:2d} (t={s:5d}): def(100/200)={gd:+7.4f} dB | noAR(p618=0)={gn:+7.4f} dB | fast(10/20)={gf:+7.4f} dB")
