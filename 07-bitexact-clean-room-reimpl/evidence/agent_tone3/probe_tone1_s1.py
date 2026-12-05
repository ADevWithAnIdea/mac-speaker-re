import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

# Probe Tone1 Slot 1 (type=15 dynamic peaking @ 574.765 Hz, Q=1.6, g=-6, R=2.0, T=-25.7483, att=100ms, rel=200ms)
# Disable Slot 0 via override ('Tone1', 14, 1.0)!
N = 4096
fs = 48000.0
f0 = 574.7650146484375

# 1. Quiet impulse (-60 dBFS) at t=2048 -> check static transfer function!
imp = array.array('f', [0.0] * (N * 2))
amp = 10.0 ** (-60.0 / 20.0)
imp[2048 * 2] = amp; imp[2048 * 2 + 1] = amp
out_q = oracle.run_box('Tone1', imp, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0)])
hq = [out_q[(2048 + i) * 2] / amp for i in range(16)]
print("Tone1 Slot 1 quiet (-60dBFS) impulse first 10:", [f"{x:.8f}" for x in hq[:10]])

# Also check -100 dBFS impulse (is it identity [1, 0, 0, ...]?)
amp2 = 10.0 ** (-100.0 / 20.0)
imp2 = array.array('f', [0.0] * (N * 2))
imp2[2048 * 2] = amp2; imp2[2048 * 2 + 1] = amp2
out_q2 = oracle.run_box('Tone1', imp2, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0)])
hq2 = [out_q2[(2048 + i) * 2] / amp2 for i in range(16)]
print("Tone1 Slot 1 quiet (-100dBFS) impulse first 10:", [f"{x:.8f}" for x in hq2[:10]])

# 2. Step sine at f0 = 574.765 Hz, -12 dBFS (starts at t=2048, runs for 24000 samples = 0.5s)
# Test block sizes bs = 1, 16, 32, 64, 128, 256, 512!
Ns = 16384
s_in = array.array('f', [0.0] * (Ns * 2))
A_s = 10.0 ** (-12.0 / 20.0)
for i in range(2048, Ns):
    v = A_s * math.sin(2.0 * math.pi * f0 * (i - 2048) / fs)
    s_in[i * 2] = v; s_in[i * 2 + 1] = v

ref_s = oracle.run_box('Tone1', s_in, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0)])
for bs in [1, 4, 8, 16, 32, 64, 128, 256]:
    o = oracle.run_box('Tone1', s_in, in_ch=2, block_size=bs, overrides=[('Tone1', 14, 1.0)])
    diffs = sum(1 for i in range(2048, Ns) if o[i * 2] != ref_s[i * 2])
    mx = max(abs(o[i * 2] - ref_s[i * 2]) for i in range(2048, Ns))
    print(f"Tone1 Slot 1 step sine bs={bs:3d} vs 512: diffs={diffs:5d}/{Ns-2048} max={mx:.3e}")

# 3. Also check L-only sine (R=0) vs L+R stereo sine vs L=-R (anti-phase)!
s_L = array.array('f', [0.0] * (Ns * 2))
s_anti = array.array('f', [0.0] * (Ns * 2))
for i in range(2048, Ns):
    v = A_s * math.sin(2.0 * math.pi * f0 * (i - 2048) / fs)
    s_L[i * 2] = v; s_L[i * 2 + 1] = 0.0
    s_anti[i * 2] = v; s_anti[i * 2 + 1] = -v

out_L = oracle.run_box('Tone1', s_L, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0)])
out_anti = oracle.run_box('Tone1', s_anti, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0)])

def rms_db(arr, start, end, ch=0):
    s = sum(arr[i*2 + ch]**2 for i in range(start, end)) / (end - start)
    return 10.0 * math.log10(s + 1e-30)

in_db = rms_db(s_in, 12000, 16000, 0)
print(f"Steady-state gain at -12 dBFS (in_rms={in_db:.3f} dBFS):")
print(f"  L==R:   {rms_db(ref_s, 12000, 16000, 0) - in_db:+.4f} dB")
print(f"  L only: {rms_db(out_L, 12000, 16000, 0) - in_db:+.4f} dB (R rms={rms_db(out_L, 12000, 16000, 1):.1f} dB)")
print(f"  L==-R:  {rms_db(out_anti, 12000, 16000, 0) - in_db:+.4f} dB")
