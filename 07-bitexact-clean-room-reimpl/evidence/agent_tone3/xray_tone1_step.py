import sys, json, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

intro = json.load(open('/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json'))
box = next(b for b in intro['boxes'] if b['name'] == 'Tone1')
params = {int(p['id']): float(p['val']) for p in box['params']}
f0_def = params[27]; Q_def = params[28]
solo1 = [('Tone1', 14, 1.0)]
fs = 48000.0

# 1. Exact BP poles (a1, a2) across f0 = 574.765, 2000, 6000, 12000 Hz at Q = 1.6 (quiet impulse bs=512)!
print("=== 1. Exact BP poles across frequencies (quiet impulse, bs=512) ===")
N = 4096 + 512
imp = array.array('f', [0.0]) * (N * 2)
imp[4096*2] = 1e-4; imp[4096*2 + 1] = 1e-4
for f0 in [574.7650756835938, 2000.0, 6000.0, 12000.0]:
    out = oracle.run_box('Tone1', imp, in_ch=2, block_size=512, overrides=solo1 + [('Tone1', 27, f0)])
    h = [out[(4096+i)*2] / 1e-4 for i in range(64)]
    s11=s12=s22=r1=r2=0.0
    for n in range(3, 35):
        u1, u2, y = -h[n-1], -h[n-2], h[n]
        s11+=u1*u1; s12+=u1*u2; s22+=u2*u2; r1+=u1*y; r2+=u2*y
    det = s11*s22 - s12*s12
    a1 = (s22*r1 - s12*r2)/det; a2 = (s11*r2 - s12*r1)/det
    b0 = h[0]; b1 = h[1] + a1*h[0]; b2 = h[2] + a1*h[1] + a2*h[0]
    w0 = 2*math.pi*f0/fs; Q = Q_def
    # Compare RBJ/bilinear vs type=1 impulse-invariant!
    al = math.sin(w0)/(2*Q); d = 1+al
    a1_rbj = -2*math.cos(w0)/d; a2_rbj = (1-al)/d
    sig = w0/(2*Q); a2_ii = math.exp(-2*sig); a1_ii = -2*math.exp(-sig)*math.cos(math.sqrt(w0*w0-sig*sig))
    # Also check: what is gain at f0?
    # Note: b0-1 = (G-1)*b0_bp, and b0+b2 = 1+a2?
    print(f"  f0={f0:8.2f}: ora a=({a1:+.7f}, {a2:.7f}) b=({b0:.7f},{b1:+.7f},{b2:.7f})")
    print(f"             RBJ a=({a1_rbj:+.7f}, {a2_rbj:.7f})  II a=({a1_ii:+.7f}, {a2_ii:.7f})")

# 2. Check quiet impulse h[0] at frame t = 0, 16, 64, 256, 512, 1024, 2048, 4096 (bs=512 vs bs=8) to see the startup transient of +0.1178 dB!
print("\n=== 2. Startup trajectory of the +0.1178 dB quiet offset (bs=8, ar=1 & ar=0) ===")
for t_imp in [0, 8, 64, 256, 512, 1024, 2048, 4096]:
    N0 = t_imp + 64
    x = array.array('f', [0.0]) * (N0 * 2)
    x[t_imp*2] = 1e-4; x[t_imp*2 + 1] = 1e-4
    out = oracle.run_box('Tone1', x, in_ch=2, block_size=8, overrides=solo1)
    h0 = out[t_imp*2] / 1e-4
    # Convert h0 to implied (G - 1) = (h0 - 1) / 0.02292865
    g_db = 20*math.log10(1.0 + (h0 - 1.0)/0.02292865)
    print(f"  t={t_imp:4d}: h[0]={h0:.9f} -> implied g = {g_db:+.6f} dB")

# 3. Clean step burst at f = f0: 0.2s quiet (-60 dBFS) -> 0.5s loud (-10 dBFS) -> 0.8s quiet (-60 dBFS)
#    across bs = 1, 8, 64, 256, 512 (ar=1) and bs = 8, 512 (ar=0)!
print("\n=== 3. Step burst (-60 -> -10 -> -60 dBFS at f0=574.765 Hz) ===")
w0 = 2*math.pi*f0_def/fs
n_pre = 4800    # 100 ms quiet
n_on  = 24000   # 500 ms loud (-10 dBFS)
n_off = 24000   # 500 ms quiet (-60 dBFS)
Nt = n_pre + n_on + n_off
a_lo = 10.0**(-60.0/20.0); a_hi = 10.0**(-10.0/20.0)
x = array.array('f', [0.0]) * (Nt * 2)
for n in range(Nt):
    amp = a_hi if (n_pre <= n < n_pre + n_on) else a_lo
    v = amp * math.sin(w0 * n)
    x[2*n] = v; x[2*n+1] = v

# Precompute BP(x_L) using exact oracle BP poles from f0_def!
# For quick gain readout, measure RMS in 1-cycle (~84 sample) windows around transitions!
def gain_at(out, center, half=42):
    si = sum(x[2*n]**2 for n in range(center-half, center+half))
    so = sum(out[2*n]**2 for n in range(center-half, center+half))
    return 10*math.log10(so/si)

times_att = [0, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
times_rel = [0, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
for bs, ar in [(8, 1.0), (64, 1.0), (256, 1.0), (512, 1.0), (512, 0.0)]:
    out = oracle.run_box('Tone1', x, in_ch=2, block_size=bs, overrides=solo1 + [('Tone1', 618, ar)])
    att_vals = [gain_at(out, n_pre + t + 42) for t in times_att]
    rel_vals = [gain_at(out, n_pre + n_on + t + 42) for t in times_rel]
    print(f"\nbs={bs:3d} ar={int(ar)}:")
    print("  ATT (ms): " + " ".join(f"{t/48:5.1f}:{v:+6.2f}" for t, v in zip(times_att, att_vals)))
    print("  REL (ms): " + " ".join(f"{t/48:5.1f}:{v:+6.2f}" for t, v in zip(times_rel, rel_vals)))
