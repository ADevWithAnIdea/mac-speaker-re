import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

# Probe Tone2 Slot 8 (type=17 dynamic low-shelf @ f0=400->360 Hz, f1=4.20902, R=2.5, T=-14.6952, g=18->3.5)
other_off = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 8]
fs = 48000.0
Ns = 24000

# 1. Sidechain frequency selectivity of type=17!
# Put loud tone (-12 dBFS) at f_sc + quiet probe (-50 dBFS) at 80 Hz (or measure at 40 Hz if f_sc=80)!
# At mvsc=0.5, quiet boost at 80 Hz is ~+7.4 dB!
print("=== 1. Tone2 Slot 8 (type=17) sidechain selectivity (loud -12 dBFS at f_sc, probe at 80 Hz, mvsc=0.5, p624=0) ===")
A_loud = 10.0 ** (-12.0 / 20.0)
A_prob = 10.0 ** (-50.0 / 20.0)
for f_sc in [40.0, 100.0, 200.0, 300.0, 374.0, 500.0, 700.0, 1000.0, 2000.0, 4000.0]:
    fp = 80.0 if abs(f_sc - 80.0) > 50 else 150.0
    s = array.array('f', [0.0] * (Ns * 2))
    for i in range(Ns):
        v = A_loud * math.sin(2*math.pi*f_sc*i/fs) + A_prob * math.sin(2*math.pi*fp*i/fs)
        s[i*2] = v; s[i*2+1] = v
    o = oracle.run_box('Tone2', s, in_ch=2, block_size=512, mvsc=0.5, overrides=other_off + [('Tone2', 624, 0.0)])
    M = 8192; start = Ns - M
    def meas(arr, f):
        re = im = 0.0
        for k in range(M):
            win = 0.5*(1 - math.cos(2*math.pi*k/M))
            ang = 2*math.pi*f*(start+k)/fs
            re += win*arr[(start+k)*2]*math.cos(ang)
            im += win*arr[(start+k)*2]*math.sin(ang)
        return 20*math.log10(math.hypot(re, im) + 1e-30)
    gdB = meas(o, fp) - meas(s, fp)
    print(f"  f_sc={f_sc:7.1f} Hz (probe={fp:.0f}Hz): gain(fp)={gdB:+7.3f} dB")

# 2. Check quiet impulse of Slot 8 at mvsc=1.0 (g=3.5, f0=360, f1=4.20902) — what EXACT static filter is it?!
# Compare against 1st-order lowshelf vs 2nd-order RBJ lowshelf vs type=2 continuous-order shelf!
N = 4096; amp = 1e-5
imp = array.array('f', [0.0] * (N * 2))
imp[2048*2] = amp; imp[2048*2+1] = amp
# Check at bs=1 and bs=512!
for bs in [1, 512]:
    o = oracle.run_box('Tone2', imp, in_ch=2, block_size=bs, mvsc=1.0, overrides=other_off)
    h = [o[(2048+i)*2]/amp for i in range(512)]
    # Fit 2nd-order biquad!
    s11=s12=s22=r1=r2=0.0
    for n in range(3, 200):
        x1, x2, y = -h[n-1], -h[n-2], h[n]
        s11 += x1*x1; s12 += x1*x2; s22 += x2*x2; r1 += x1*y; r2 += x2*y
    det = s11*s22 - s12*s12
    a1 = (s22*r1 - s12*r2)/det
    a2 = (s11*r2 - s12*r1)/det
    b0 = h[0]; b1 = h[1] + a1*h[0]; b2 = h[2] + a1*h[1] + a2*h[0]
    # Simulate
    y = [0.0]*512
    for n in range(512):
        y[n] = (b0 if n==0 else 0) + (b1 if n==1 else 0) + (b2 if n==2 else 0) - (a1*y[n-1] if n>=1 else 0) - (a2*y[n-2] if n>=2 else 0)
    mx = max(abs(y[n] - h[n]) for n in range(512))
    print(f"\nSlot 8 quiet (mvsc=1.0, bs={bs}) 2nd-order fit max_err={mx:.3e}:")
    print(f"  b = [{b0:.9f}, {b1:.9f}, {b2:.9f}]")
    print(f"  a = [1.0, {a1:.9f}, {a2:.9f}]")
    print(f"  DC gain = {(b0+b1+b2)/(1+a1+a2):.6f} ({20*math.log10(abs((b0+b1+b2)/(1+a1+a2))):+.4f} dB), Nyq = {(b0-b1+b2)/(1-a1+a2):.6f}")
