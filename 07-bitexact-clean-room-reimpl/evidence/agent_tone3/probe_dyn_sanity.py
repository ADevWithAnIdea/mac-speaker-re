import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

fs = 48000.0
amp = 1e-5

# 1. Tone1 Slot 1 quiet impulse at DIFFERENT times t = 0, 1024, 2048, 8192, 24000 for bs=1, 4, 8, 512!
print("=== 1. Tone1 Slot 1 quiet impulse vs impulse time t and block_size ===")
for bs in [1, 4, 8, 512]:
    vals = []
    for t_imp in [0, 1024, 2048, 8192, 24000]:
        N = t_imp + 1024
        imp = array.array('f', [0.0] * (N * 2))
        imp[t_imp * 2] = amp; imp[t_imp * 2 + 1] = amp
        out = oracle.run_box('Tone1', imp, in_ch=2, block_size=bs, overrides=[('Tone1', 14, 1.0)])
        h0 = out[t_imp * 2] / amp
        vals.append(f"t={t_imp}:{h0:.7f}")
    print(f"  bs={bs:3d}: " + " | ".join(vals))

# 2. Tone2 Slot 8 quiet impulse across mvsc = 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.00 at t=2048 AND t=16384!
other_off = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 8]
print("\n=== 2. Tone2 Slot 8 quiet impulse across mvsc at t=2048 vs t=16384 ===")
for t_imp in [2048, 16384]:
    print(f"  --- t_imp = {t_imp} ---")
    N = t_imp + 2048
    imp = array.array('f', [0.0] * (N * 2))
    imp[t_imp * 2] = amp; imp[t_imp * 2 + 1] = amp
    for v in [0.50, 0.60, 0.70, 0.75, 0.80, 0.90, 1.00]:
        out = oracle.run_box('Tone2', imp, in_ch=2, block_size=512, overrides=other_off + [('Tone2', 3, v)])
        h = [out[(t_imp + i) * 2] / amp for i in range(2048)]
        def g_at(f):
            w = 2*math.pi*f/fs
            re = sum(h[k]*math.cos(w*k) for k in range(2048))
            im = -sum(h[k]*math.sin(w*k) for k in range(2048))
            return 20*math.log10(math.hypot(re, im))
        print(f"    v={v:.2f}: h0={h[0]:.7f} | 40Hz={g_at(40):+6.2f} 100Hz={g_at(100):+6.2f} 200Hz={g_at(200):+6.2f} 400Hz={g_at(400):+6.2f}")
