import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

fs = 48000.0
f0 = 574.7650146484375

# 1. Check bs=12 quiet impulse at t=2048 vs t=24000 AND check Tone1 NO OVERRIDES (default) at bs=1,4,8,512!
amp = 1e-5
for t_imp in [2048, 24000]:
    N = t_imp + 256
    imp = array.array('f', [0.0] * (N * 2))
    imp[t_imp * 2] = amp; imp[t_imp * 2 + 1] = amp
    o12 = oracle.run_box('Tone1', imp, in_ch=2, block_size=12, overrides=[('Tone1', 14, 1.0)])
    print(f"bs=12 t={t_imp}: h[0]={o12[t_imp*2]/amp:.9f}")

# 2. Sample-by-sample comparison of noAR step sine (-12 dBFS @ f0, starts at t=2048) across bs=512, 64, 8, 4, 1!
# Also compare against quiet (-100 dBFS) scaled up by 10^((-12 - (-100))/20) to see EXACT sample where compression starts!
Ns = 4096
A_hi = 10.0 ** (-12.0 / 20.0)
A_lo = 1e-5
s_hi = array.array('f', [0.0] * (Ns * 2))
s_lo = array.array('f', [0.0] * (Ns * 2))
for i in range(2048, Ns):
    s = math.sin(2.0 * math.pi * f0 * (i - 2048) / fs)
    s_hi[i*2] = A_hi * s; s_hi[i*2+1] = A_hi * s
    s_lo[i*2] = A_lo * s; s_lo[i*2+1] = A_lo * s

print("\n=== Sample-by-sample onset of compression (noAR, p618=0, -12 dBFS sine starting at t=2048) ===")
for bs in [1, 4, 8, 64, 512]:
    ohi = oracle.run_box('Tone1', s_hi, in_ch=2, block_size=bs, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])
    olo = oracle.run_box('Tone1', s_lo, in_ch=2, block_size=bs, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])
    scale = A_hi / A_lo
    first_diff = None
    first_1pct = None
    for i in range(2048, Ns):
        y_lin = olo[i*2] * scale
        diff = abs(ohi[i*2] - y_lin)
        if first_diff is None and diff > 1e-5:
            first_diff = (i - 2048, diff, ohi[i*2], y_lin)
        if first_1pct is None and abs(y_lin) > 0.05 and diff / abs(y_lin) > 0.01:
            first_1pct = (i - 2048, diff / abs(y_lin))
    print(f"  bs={bs:3d}: first_diff(>1e-5) at +{first_diff[0] if first_diff else None} (diff={first_diff[1]:.2e}) | first_1% at +{first_1pct[0] if first_1pct else None}")

# 3. Check EVERY sample of ratio ohi[t] / olo_scaled[t] near onset for bs=512 (t = 2048..2600 in steps of 8)!
ohi512 = oracle.run_box('Tone1', s_hi, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])
olo512 = oracle.run_box('Tone1', s_lo, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])
scale = A_hi / A_lo
print("\nbs=512 noAR ratio ohi/y_lin every 32 samples (first 2048 samples):")
for off in range(0, 1024, 32):
    # pick max-amplitude sample in [off, off+32)
    best_k = max(range(off, off+32), key=lambda k: abs(olo512[(2048+k)*2]))
    r = ohi512[(2048+best_k)*2] / (olo512[(2048+best_k)*2] * scale)
    print(f"  +{best_k:4d}: ratio={r:.6f} ({20*math.log10(abs(r)):+.4f} dB)")
