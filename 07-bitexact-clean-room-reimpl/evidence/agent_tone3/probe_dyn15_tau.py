import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

# 1. Measure EXACT envelope time constants of Tone1 Slot 1 (p618=0 AND p618=1)
# Use a step sine at f0 = 574.765 Hz jumping between -22 dBFS (in linear region: ~-1.8 dB)
# and -16 dBFS (in linear region: ~-4.8 dB) — staying strictly INSIDE the linear 2:1 region
# so there is NO threshold crossing and NO clamp distortion!
fs = 48000.0; f0 = 574.7650146484375
Ns = 48000
A1 = 10.0 ** (-22.0 / 20.0)
A2 = 10.0 ** (-16.0 / 20.0)
sig = array.array('f', [0.0]*(Ns*2))
for i in range(Ns):
    A = A2 if (12000 <= i < 28000) else A1
    v = A * math.sin(2*math.pi*f0*i/fs)
    sig[i*2] = v; sig[i*2+1] = v

for name, p618, att, rel in [
    ("noAR (p618=0)", 0.0, 100.0, 200.0),
    ("AR 100/200",    1.0, 100.0, 200.0),
    ("AR 20/100",     1.0,  20.0, 100.0),
    ("AR 50/50",      1.0,  50.0,  50.0),
]:
    o = oracle.run_box('Tone1', sig, in_ch=2, block_size=512,
                       overrides=[('Tone1', 14, 1.0), ('Tone1', 618, p618), ('Tone1', 616, att), ('Tone1', 617, rel)])
    print(f"\n=== {name} (step -22 -> -16 dBFS at t=12000, back to -22 at t=28000, bs=512) ===")
    # Measure gain over 256-sample windows around attack (t=12000..18000) and release (t=28000..38000)
    def g_win(t0, w=256):
        pi = sum(sig[i*2]**2 for i in range(t0, t0+w))
        po = sum(o[i*2]**2 for i in range(t0, t0+w))
        return 10*math.log10(po/pi)
    g_lo = g_win(10000, 1024)
    g_hi = g_win(26000, 1024)
    print(f"  steady lo={g_lo:+.4f} dB, hi={g_hi:+.4f} dB, span={g_hi-g_lo:+.4f} dB")
    # Print normalized progress (g(t) - g_lo)/(g_hi - g_lo) during attack:
    att_pts = []
    for dt in [256, 512, 1024, 1536, 2048, 3072, 4800, 7200, 9600]:
        g = g_win(12000 + dt, 256)
        p = (g - g_lo) / (g_hi - g_lo)
        att_pts.append(f"{dt*1000/fs:5.1f}ms:{p:.3f}")
    print("  ATTACK : " + " | ".join(att_pts))
    rel_pts = []
    for dt in [256, 512, 1024, 1536, 2048, 3072, 4800, 7200, 9600, 14400]:
        g = g_win(28000 + dt, 256)
        p = (g - g_hi) / (g_lo - g_hi)
        rel_pts.append(f"{dt*1000/fs:5.1f}ms:{p:.3f}")
    print("  RELEASE: " + " | ".join(rel_pts))
