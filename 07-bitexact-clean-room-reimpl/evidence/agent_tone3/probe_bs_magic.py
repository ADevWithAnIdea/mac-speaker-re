import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

fs = 48000.0
f0 = 574.7650146484375
N = 4096
amp = 1e-5
imp = array.array('f', [0.0] * (N * 2))
imp[2048 * 2] = amp; imp[2048 * 2 + 1] = amp

print("=== 1. Fine bs sweep 1..16 on Tone1 Slot 1 quiet impulse ===")
for bs in [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16]:
    out = oracle.run_box('Tone1', imp, in_ch=2, block_size=bs, overrides=[('Tone1', 14, 1.0)])
    h = [out[(2048 + i) * 2] / amp for i in range(1024)]
    w = 2*math.pi*f0/fs
    re = sum(h[k]*math.cos(w*k) for k in range(1024))
    im = -sum(h[k]*math.sin(w*k) for k in range(1024))
    gdB = 20*math.log10(math.hypot(re, im))
    print(f"  bs={bs:2d}: h[0]={h[0]:.9f}  |H(f0)|={gdB:+.6f} dB")

print("\n=== 2. Check Tone1 Slot 1 quiet impulse with noAR (p618=0), zero input, amp=1e-10, and AlgVer=0 (p12=0) ===")
for name, ovs in [
    ("noAR p618=0", [('Tone1', 14, 1.0), ('Tone1', 618, 0.0)]),
    ("AlgVer=0",    [('Tone1', 14, 1.0), ('Tone1', 12, 0.0)]),
    ("att=0,rel=0", [('Tone1', 14, 1.0), ('Tone1', 616, 0.0), ('Tone1', 617, 0.0)]),
]:
    out = oracle.run_box('Tone1', imp, in_ch=2, block_size=512, overrides=ovs)
    h = [out[(2048 + i) * 2] / amp for i in range(1024)]
    w = 2*math.pi*f0/fs
    re = sum(h[k]*math.cos(w*k) for k in range(1024))
    im = -sum(h[k]*math.sin(w*k) for k in range(1024))
    gdB = 20*math.log10(math.hypot(re, im))
    print(f"  {name:14s}: h[0]={h[0]:.9f}  |H(f0)|={gdB:+.6f} dB")

# Check zero input (is there denormal/dither noise?)
z = array.array('f', [0.0] * (N * 2))
oz = oracle.run_box('Tone1', z, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0)])
print("Zero input max abs:", max(abs(x) for x in oz))

# Check amp = 1e-10!
imp10 = array.array('f', [0.0] * (N * 2))
imp10[2048 * 2] = 1e-10; imp10[2048 * 2 + 1] = 1e-10
o10 = oracle.run_box('Tone1', imp10, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0)])
print("amp=1e-10 h[0]:", o10[2048 * 2] / 1e-10)

# 3. Check ALL 5 type=15 slots of Tone2 individually on quiet impulse at bs=1 vs bs=512!
print("\n=== 3. Tone2 individual type=15 slots on quiet impulse (bs=512 vs bs=1) ===")
for slot, f_s in [(0, 1910.006), (2, 948.35), (3, 120.133), (10, 206.547), (13, 610.572)]:
    ovs = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != slot]
    o512 = oracle.run_box('Tone2', imp, in_ch=2, block_size=512, mvsc=1.0, overrides=ovs)
    o1   = oracle.run_box('Tone2', imp, in_ch=2, block_size=1,   mvsc=1.0, overrides=ovs)
    h512 = [o512[(2048+i)*2]/amp for i in range(1024)]
    h1   = [o1[(2048+i)*2]/amp   for i in range(1024)]
    w = 2*math.pi*f_s/fs
    g512 = 20*math.log10(math.hypot(sum(h512[k]*math.cos(w*k) for k in range(1024)), -sum(h512[k]*math.sin(w*k) for k in range(1024))))
    g1   = 20*math.log10(math.hypot(sum(h1[k]*math.cos(w*k) for k in range(1024)),   -sum(h1[k]*math.sin(w*k) for k in range(1024))))
    print(f"  Tone2 Slot {slot:2d} ({f_s:7.2f} Hz): bs512={g512:+.6f} dB (h0={h512[0]:.7f}) | bs1={g1:+.6f} dB (h0={h1[0]:.7f})")
