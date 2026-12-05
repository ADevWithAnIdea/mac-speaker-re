import sys, array, math, ctypes
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

fs = 48000.0

# 1. Check Tone2 Slot 8 (type=17) step response (attack vs release!) with p627=0 (default noAR!)
# Step 100 Hz sine between -22 dBFS (~+4.5 dB) and -16 dBFS (~+1.0 dB) at mvsc=0.5!
other_off = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 8]
Ns = 32768
A1 = 10.0 ** (-22.0 / 20.0)
A2 = 10.0 ** (-16.0 / 20.0)
sig = array.array('f', [0.0]*(Ns*2))
for i in range(Ns):
    A = A2 if (10240 <= i < 20480) else A1
    v = A * math.sin(2*math.pi*100.0*i/fs)
    sig[i*2] = v; sig[i*2+1] = v
o = oracle.run_box('Tone2', sig, in_ch=2, block_size=512, mvsc=0.5, overrides=other_off)
def gw(t0, w=512):
    return 10*math.log10(sum(o[i*2]**2 for i in range(t0, t0+w)) / sum(sig[i*2]**2 for i in range(t0, t0+w)))
glo = gw(8192, 1024); ghi = gw(18432, 1024)
print(f"=== 1. Tone2 Slot 8 (type=17, default noAR, mvsc=0.5) step 100Hz -22 <-> -16 dBFS ===")
print(f"  steady lo={glo:+.3f} dB, hi={ghi:+.3f} dB")
att = [f"{dt*1000/fs:5.1f}ms:{(gw(10240+dt,256)-glo)/(ghi-glo):.3f}" for dt in [256, 512, 1024, 1536, 2048, 3072, 4800]]
rel = [f"{dt*1000/fs:5.1f}ms:{(gw(20480+dt,256)-ghi)/(glo-ghi):.3f}" for dt in [256, 512, 1024, 1536, 2048, 3072, 4800]]
print("  ATTACK (level UP, gain DOWN):  " + " | ".join(att))
print("  RELEASE (level DOWN, gain UP): " + " | ".join(rel))

# 2. Check Tone2 Slot 8 sidechain cutoff & order precisely (probe gain at 80 Hz vs loud -16 dBFS tone at f_sc)!
print("\n=== 2. Tone2 Slot 8 (type=17, mvsc=0.5, f0=372.67 Hz) exact sidechain LP selectivity (-16 dBFS at f_sc) ===")
Ns2 = 24000; M = 12000; fp = 80.0
Al = 10.0 ** (-16.0 / 20.0); Ap = 1e-4
for f_sc in [40.0, 100.0, 200.0, 300.0, 372.0, 440.0, 520.0, 640.0, 800.0, 1000.0]:
    s = array.array('f', [0.0]*(Ns2*2))
    for i in range(Ns2):
        v = Al * math.sin(2*math.pi*f_sc*i/fs)
        if f_sc != fp: v += Ap * math.sin(2*math.pi*fp*i/fs)
        s[i*2] = v; s[i*2+1] = v
    o8 = oracle.run_box('Tone2', s, in_ch=2, block_size=512, mvsc=0.5, overrides=other_off)
    start = Ns2 - M
    re_o=im_o=re_i=im_i=0.0
    for k in range(M):
        ang = 2*math.pi*fp*(start+k)/fs; c, sn = math.cos(ang), math.sin(ang)
        re_o += o8[(start+k)*2]*c; im_o += o8[(start+k)*2]*sn
        re_i += s[(start+k)*2]*c;  im_i += s[(start+k)*2]*sn
    gdB = 20*math.log10(math.hypot(re_o, im_o)/math.hypot(re_i, im_i))
    # Implied sc attenuation relative to 40 Hz (slope=0.6 dB/dB):
    u = f_sc / 372.67
    lp1 = -10*math.log10(1 + u**2)
    lp2 = -10*math.log10(1 + u**4)
    lp4 = -10*math.log10(1 + u**8)
    print(f"  f_sc={f_sc:6.1f} Hz: gain(80Hz)={gdB:+6.3f} dB | LP1={lp1:+6.2f} LP2={lp2:+6.2f} LP4={lp4:+6.2f}")

# 3. Check Tone2 Slot 8 quiet impulse (t=16384, mvsc=0.5 & 1.0) vs our 1st-order shelf formula K = 2*tan(pi*f0/fs)!
N = 16384 + 1024; amp = 1e-5
imp = array.array('f', [0.0]*(N*2))
imp[16384*2] = amp; imp[16384*2+1] = amp
print("\n=== 3. Tone2 Slot 8 quiet impulse vs K = 2*tan(pi*f0/fs) 1st-order shelf ===")
for v, g_v, f0_v in [(0.25, 12.3468, 385.197), (0.50, 7.5338, 372.671), (0.75, 5.5169, 366.281), (1.00, 3.5000, 360.000)]:
    o8 = oracle.run_box('Tone2', imp, in_ch=2, block_size=512, mvsc=v, overrides=other_off)
    h_ora = array.array('f', [o8[(16384+i)*2]/amp for i in range(512)])
    # Simulate 1st-order shelf with G = 10^((g_v + 0.1178)/20) and K = 2*tan(pi*f0_v/fs)
    G = 10.0 ** ((g_v + 0.1178) / 20.0)
    K = 2.0 * math.tan(math.pi * f0_v / fs)
    Kp = K / G; d = 1.0 + Kp
    b0 = (1.0 + K)/d; b1 = (K - 1.0)/d; a1 = (Kp - 1.0)/d
    h_pred = array.array('f', [0.0]*512)
    z = 0.0
    for i in range(512):
        x = 1.0 if i==0 else 0.0
        y = b0*x + z; z = b1*x - a1*y
        h_pred[i] = y
    cmp = oracle.compare_f32(h_ora, h_pred)
    print(f"  mvsc={v:.2f} (g={g_v:.2f}, f0={f0_v:.2f}): SNR={cmp['snr_db']:6.2f} dB max_abs={cmp['max_abs']:.3e} (h_ora[0]={h_ora[0]:.6f} vs pred={h_pred[0]:.6f})")
