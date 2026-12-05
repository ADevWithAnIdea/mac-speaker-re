import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

fs = 48000.0; f0 = 574.7650146484375

# 1. Detector metric: |x| (mean-abs) vs x^2 (RMS) vs peak!
# Compare a single sine at f0 vs a 2-tone signal (f0 - 40 Hz and f0 + 40 Hz, equal amplitude, both well inside Q=1.6 BP!)
# For 2 equal sines at the SAME total RMS power as 1 sine:
#   - RMS (x^2) is IDENTICAL (0.00 dB diff)
#   - Peak is +3.01 dB HIGHER
#   - Mean-abs (|x|) is -0.88 dB LOWER (2/pi vs (2/pi)*sqrt(2)*(2/pi) -> actually mean(|cos A + cos B|)/sqrt(2) = 0.573 vs 0.6366 = -0.91 dB!)
Ns = 24000
print("=== 1. Detector metric test: 1-tone vs 2-tone at IDENTICAL RMS (L==R, p618=0, bs=512) ===")
# Pick level in linear region: peak = -20 dBFS -> RMS = -23.01 dBFS
A1 = 10.0 ** (-20.0 / 20.0)
# 2 tones at f0-20 and f0+20 (BP attenuation at +-20Hz for Q=1.6 is only -0.05 dB! Adjust slightly for exact BP RMS!)
f_a, f_b = f0 - 20.0, f0 + 20.0
# BP gain at f_a, f_b:
def bp_mag(f):
    u = f / f0
    return 1.0 / math.sqrt(1.0 + (1.6*(u - 1.0/u))**2)
# Scale 2-tone amplitude so BP-filtered RMS equals 1-tone RMS!
A2 = A1 / math.sqrt(bp_mag(f_a)**2 + bp_mag(f_b)**2)
s1 = array.array('f', [0.0]*(Ns*2))
s2 = array.array('f', [0.0]*(Ns*2))
for i in range(Ns):
    v1 = A1 * math.sin(2*math.pi*f0*i/fs)
    v2 = A2 * (math.sin(2*math.pi*f_a*i/fs) + math.sin(2*math.pi*f_b*i/fs))
    s1[i*2] = v1; s1[i*2+1] = v1
    s2[i*2] = v2; s2[i*2+1] = v2
o1 = oracle.run_box('Tone1', s1, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])
o2 = oracle.run_box('Tone1', s2, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])
p1i = sum(s1[i*2]**2 for i in range(12000, Ns)); p1o = sum(o1[i*2]**2 for i in range(12000, Ns))
p2i = sum(s2[i*2]**2 for i in range(12000, Ns)); p2o = sum(o2[i*2]**2 for i in range(12000, Ns))
print(f"  1-tone gain = {10*math.log10(p1o/p1i):+.4f} dB")
print(f"  2-tone gain = {10*math.log10(p2o/p2i):+.4f} dB  (diff = {10*math.log10(p2o/p2i) - 10*math.log10(p1o/p1i):+.4f} dB)")

# 2. Measure EXACT sidechain BP filter by putting quiet probe at f0 AND loud tone at f_sc at LEVEL ADJUSTED so gain(f0) is in linear region,
# OR simply vary loud tone level at f_sc=300Hz, 400Hz, 800Hz, 1200Hz and compare to f_sc=574.765Hz!
# Better: use a QUIET probe at f0=574.765Hz ONLY if f_sc is far enough, OR use a 48000-sample FFT/synchronous demod with exact bin alignment!
print("\n=== 2. Exact sidechain BP response (exact integer-cycle demod, -14 dBFS loud tone at f_sc, bs=512, p618=0) ===")
# Use M = 12000 samples (4 Hz bin spacing!) and pick exact multiples of 4 Hz for f_sc and f_p!
M = 12000; Ns2 = 24000
fp = 576.0 # 144 * 4 Hz (exact integer cycles in 12000!)
A_loud = 10.0 ** (-14.0 / 20.0)
A_prob = 1e-4
for f_sc in [200.0, 300.0, 400.0, 480.0, 520.0, 576.0, 640.0, 720.0, 860.0, 1000.0, 1200.0]:
    s = array.array('f', [0.0]*(Ns2*2))
    for i in range(Ns2):
        v = A_loud * math.sin(2*math.pi*f_sc*i/fs)
        if f_sc != fp: v += A_prob * math.sin(2*math.pi*fp*i/fs)
        s[i*2] = v; s[i*2+1] = v
    o = oracle.run_box('Tone1', s, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])
    start = Ns2 - M
    re_o=im_o=re_i=im_i=0.0
    for k in range(M):
        ang = 2*math.pi*fp*(start+k)/fs
        c, sn = math.cos(ang), math.sin(ang)
        re_o += o[(start+k)*2]*c; im_o += o[(start+k)*2]*sn
        re_i += s[(start+k)*2]*c; im_i += s[(start+k)*2]*sn
    gdB = 20*math.log10(math.hypot(re_o, im_o)/math.hypot(re_i, im_i))
    # Invert gain curve (linear slope -0.5, threshold around -25.75, +0.118 offset -> implied_lvl = -25.75 - 2*(gdB - 0.118))
    u = f_sc / f0
    bp_q16 = -10*math.log10(1.0 + (1.6*(u - 1.0/u))**2)
    bp_q08 = -10*math.log10(1.0 + (0.8*(u - 1.0/u))**2)
    print(f"  f_sc={f_sc:6.1f} Hz: gain(576Hz)={gdB:+7.4f} dB | BP(Q=1.6)={bp_q16:+6.2f} dB | BP(Q=0.8)={bp_q08:+6.2f} dB")

# 3. Check Slot 8 (type=17) quiet impulse across bs=1, 2, 4, 8, 16, 64, 512 at mvsc=1.0!
print("\n=== 3. Tone2 Slot 8 (type=17) quiet impulse across bs=1..512 (mvsc=1.0) ===")
other_off = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 8]
N = 4096; amp = 1e-5
imp = array.array('f', [0.0]*(N*2))
imp[2048*2] = amp; imp[2048*2+1] = amp
for bs in [1, 2, 4, 8, 16, 64, 512]:
    o = oracle.run_box('Tone2', imp, in_ch=2, block_size=bs, mvsc=1.0, overrides=other_off)
    h = [o[(2048+i)*2]/amp for i in range(64)]
    print(f"  bs={bs:3d}: h[0]={h[0]:.8f} h[1]={h[1]:+.8f} h[2]={h[2]:+.8f} h[3]={h[3]:+.8f}")
