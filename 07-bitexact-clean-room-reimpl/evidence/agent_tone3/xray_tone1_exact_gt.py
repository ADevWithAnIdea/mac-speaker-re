import sys, json, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

intro = json.load(open('/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json'))
box = next(b for b in intro['boxes'] if b['name'] == 'Tone1')
params = {int(p['id']): float(p['val']) for p in box['params']}
f0_def = params[27]; Q_def = params[28]
solo1 = [('Tone1', 14, 1.0)]
fs = 48000.0

# 1. Exact BP poles at t = 48000 (1.0s warmup, ZERO startup transient!) for f0 = 574.765 and 12000 Hz!
print("=== 1. Exact BP poles after 1.0s warmup (t=48000, bs=512) ===")
Nw = 48000 + 512
imp = array.array('f', [0.0]) * (Nw * 2)
imp[48000*2] = 1e-4; imp[48000*2 + 1] = 1e-4
for f0 in [574.7650756835938, 12000.0]:
    out = oracle.run_box('Tone1', imp, in_ch=2, block_size=512, overrides=solo1 + [('Tone1', 27, f0)])
    h = [out[(48000+i)*2] / 1e-4 for i in range(64)]
    s11=s12=s22=r1=r2=0.0
    for n in range(3, 35):
        u1, u2, y = -h[n-1], -h[n-2], h[n]
        s11+=u1*u1; s12+=u1*u2; s22+=u2*u2; r1+=u1*y; r2+=u2*y
    det = s11*s22 - s12*s12
    a1 = (s22*r1 - s12*r2)/det; a2 = (s11*r2 - s12*r1)/det
    w0 = 2*math.pi*f0/fs; al = math.sin(w0)/(2*Q_def); d = 1+al
    print(f"  f0={f0:8.2f}: ora a=({a1:+.8f}, {a2:.8f}) vs RBJ a=({-2*math.cos(w0)/d:+.8f}, {(1-al)/d:.8f}) diff=({a1-(-2*math.cos(w0)/d):+.2e}, {a2-(1-al)/d:+.2e})")

# 2. EXTRACT EXACT SAMPLE-BY-SAMPLE G(t) ON A CLEAN STEP AT f0 = 6000 Hz (period = 8 samples!!)!
#    Use f0 = 6000 Hz, Q = 1.6, thresh = -25.7483, gmax = -6.0, ratio = 2.0
#    Signal: 4096 quiet (-60 dBFS) -> 24000 loud (-10 dBFS, well above -6 dB clamp!) -> 24000 quiet (-60 dBFS)!
#    Since y[t] = x[t] + (G[t] - 1) * bp[t], we compute bp[t] with exact RBJ BP(6000, 1.6),
#    and at every sample where |bp[t]| > 0.5*amp, G[t] = 1 + (y[t] - x[t]) / bp[t]!!
print("\n=== 2. Exact sample-by-sample G(t) on step at f0 = 6000 Hz (period=8) ===")
f0 = 6000.0; w0 = 2*math.pi*f0/fs; Q = Q_def
al = math.sin(w0)/(2*Q); d = 1+al
bp_b0 = al/d; bp_b2 = -al/d; bp_a1 = -2*math.cos(w0)/d; bp_a2 = (1-al)/d

n_pre = 8192; n_on = 16384; n_off = 24576; Nt = n_pre + n_on + n_off
a_lo = 10.0**(-60.0/20.0); a_hi = 10.0**(-10.0/20.0)
x = array.array('f', [0.0]) * (Nt * 2)
for n in range(Nt):
    amp = a_hi if (n_pre <= n < n_pre + n_on) else a_lo
    v = amp * math.sin(w0 * n + 0.3)
    x[2*n] = v; x[2*n+1] = v

# Compute exact BP(x_L)
bp = [0.0] * Nt
z1 = z2 = 0.0
for n in range(Nt):
    xi = x[2*n]
    yi = bp_b0 * xi + z1
    z1 = -bp_a1 * yi + z2
    z2 = bp_b2 * xi - bp_a2 * yi
    bp[n] = yi

def extract_G_curve(out, start, length):
    # Return G(t) at every sample where |bp[t]| > 0.3 * local amp
    pts = []
    for k in range(length):
        idx = start + k
        amp = a_hi if (n_pre <= idx < n_pre + n_on) else a_lo
        if abs(bp[idx]) > 0.4 * amp:
            G = 1.0 + (out[2*idx] - x[2*idx]) / bp[idx]
            pts.append((k, G))
    return pts

# A) ar = 0 (noAR) at bs = 8 and bs = 512: inspect exact step response of the gain smoother!
for bs in [8, 512]:
    out = oracle.run_box('Tone1', x, in_ch=2, block_size=bs, overrides=solo1 + [('Tone1', 27, f0), ('Tone1', 618, 0.0)])
    pts = extract_G_curve(out, n_pre, 4096)
    # Sample at specific k offsets
    print(f"\nnoAR (ar=0) f0=6kHz bs={bs}: G(k) [linear] and g_db(k) after step UP:")
    for kt in [0, 8, 16, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4000]:
        # find closest point to kt
        k, G = min(pts, key=lambda p: abs(p[0]-kt))
        print(f"  k={k:4d} ({k/48:5.2f}ms): G={G:.7f} ({20*math.log10(G):+.5f} dB)")

# B) ar = 1 (att=100ms, rel=200ms) across bs = 1, 8, 64, 256, 512 at f0 = 6000 Hz!
print("\nAR (ar=1, att=100ms, rel=200ms) f0=6kHz (period=8) across bs = 8, 64, 256, 512:")
for bs in [8, 64, 256, 512]:
    out = oracle.run_box('Tone1', x, in_ch=2, block_size=bs, overrides=solo1 + [('Tone1', 27, f0), ('Tone1', 618, 1.0)])
    pts = extract_G_curve(out, n_pre, 16384)
    row = []
    for kt in [0, 256, 512, 1024, 2048, 4096, 8192, 12288]:
        k, G = min(pts, key=lambda p: abs(p[0]-kt))
        row.append(f"{kt/48:5.1f}ms:{20*math.log10(G):+6.3f}")
    print(f"  bs={bs:3d} ATT: " + " ".join(row))
