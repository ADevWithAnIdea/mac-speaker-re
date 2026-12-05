import sys, json, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

intro = json.load(open('/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json'))
box = next(b for b in intro['boxes'] if b['name'] == 'Tone1')
params = {int(p['id']): float(p['val']) for p in box['params']}
f0 = params[27]; Q = params[28]; thresh = params[30]
solo1 = [('Tone1', 14, 1.0)]
fs = 48000.0
w0 = 2*math.pi*f0/fs

# 1. ANTI-PHASE PROBE (+1e-3 on L, -1e-3 on R -> ZERO sidechain perturbation!) at 0 dBFS, -18 dBFS, -50 dBFS!
print("=== 1. Exact audio filter biquad via anti-phase probe (ZERO sidechain perturbation!) ===")
N2 = 48000
for drv_db in [-50.0, -20.0, 0.0]:
    amp = 10.0**(drv_db/20.0)
    x0 = array.array('f', [0.0]) * (N2 * 2)
    for n in range(N2):
        v = amp * math.sin(w0 * n)
        x0[2*n] = v; x0[2*n+1] = v
    x1 = array.array('f', x0)
    eps = 1e-3
    x1[40960*2] += eps; x1[40960*2 + 1] -= eps
    for bs in [1, 512]:
        y0 = oracle.run_box('Tone1', x0, in_ch=2, block_size=bs, overrides=solo1)
        y1 = oracle.run_box('Tone1', x1, in_ch=2, block_size=bs, overrides=solo1)
        h = [(y1[(40960+i)*2] - y0[(40960+i)*2]) / eps for i in range(64)]
        # Fit biquad from h[3..40]
        s11=s12=s22=r1=r2=0.0
        for n in range(3, 40):
            u1, u2, y = -h[n-1], -h[n-2], h[n]
            s11+=u1*u1; s12+=u1*u2; s22+=u2*u2; r1+=u1*y; r2+=u2*y
        det = s11*s22 - s12*s12
        if abs(det) > 1e-20:
            a1 = (s22*r1 - s12*r2)/det; a2 = (s11*r2 - s12*r1)/det
            b0 = h[0]; b1 = h[1] + a1*h[0]; b2 = h[2] + a1*h[1] + a2*h[0]
            res = max(abs(h[n] + a1*h[n-1] + a2*h[n-2]) for n in range(3, 40))
            # Evaluate |H(e^{jw0})| in dB!
            def H_at(w):
                br = b0 + b1*math.cos(w) + b2*math.cos(2*w); bi = -b1*math.sin(w) - b2*math.sin(2*w)
                ar = 1 + a1*math.cos(w) + a2*math.cos(2*w); ai = -a1*math.sin(w) - a2*math.sin(2*w)
                return math.hypot(br, bi)/math.hypot(ar, ai)
            g_f0 = 20*math.log10(H_at(w0))
            g_dc = 20*math.log10(H_at(0.0))
            g_nyq = 20*math.log10(H_at(math.pi))
            print(f"  drv={drv_db:+5.1f} bs={bs:3d}: b=({b0:.7f},{b1:.7f},{b2:.7f}) a=({a1:.7f},{a2:.7f}) res={res:.1e} | g(f0)={g_f0:+.5f} dc={g_dc:+.5f} nyq={g_nyq:+.5f}")
        else:
            print(f"  drv={drv_db:+5.1f} bs={bs:3d}: h[0]={h[0]:.9f} h[1]={h[1]:+.2e} (UNITY/FLAT)")

# Compare with exact RBJ peaking EQ and exact `type=1` peaking EQ at g = -6.0 dB and g = -5.9857 dB!
print("\nReference filters at f0=574.765, Q=1.6, g=-6.0 dB:")
for g_test in [-6.0, -5.985714, -5.8838]:
    G = 10.0**(g_test/20.0); A = math.sqrt(G)
    al = math.sin(w0)/(2*Q)
    # 1. RBJ peaking: b = [1+al*A, -2cos, 1-al*A], a = [1+al/A, -2cos, 1-al/A]
    d = 1 + al/A
    print(f"  RBJ g={g_test:+.4f}: b=({(1+al*A)/d:.7f},{-2*math.cos(w0)/d:.7f},{(1-al*A)/d:.7f}) a=({-2*math.cos(w0)/d:.7f},{(1-al/A)/d:.7f})")
    # 2. Bilinear analog peaking: s^2 + s*w0*A/Q + w0^2 / (s^2 + s*w0/(Q*A) + w0^2) with K=tan(w0/2)
    K = math.tan(w0/2); K2 = K*K
    dn = K2 + K/(Q*A) + 1
    print(f"  Bil g={g_test:+.4f}: b=({(K2+K*A/Q+1)/dn:.7f},{2*(K2-1)/dn:.7f},{(K2-K*A/Q+1)/dn:.7f}) a=({2*(K2-1)/dn:.7f},{(K2-K/(Q*A)+1)/dn:.7f})")
    # 3. AlgVer=0 (constant-Q boost / parallel BP inverted!): H_cut = 1 / (1 + (1/G - 1)*BP) = (s^2 + s*w0/Q + w0^2)/(s^2 + s*w0/(Q*G) + w0^2)!
    dn0 = K2 + K/(Q*G) + 1
    print(f"  Av0 g={g_test:+.4f}: b=({(K2+K/Q+1)/dn0:.7f},{2*(K2-1)/dn0:.7f},{(K2-K/Q+1)/dn0:.7f}) a=({2*(K2-1)/dn0:.7f},{(K2-K/(Q*G)+1)/dn0:.7f})")
    # 4. Parallel BP with fixed poles: y = x + (G-1)*BP(x) -> (K2 + G*K/Q + 1) / (K2 + K/Q + 1)
    dnp = K2 + K/Q + 1
    print(f"  Par g={g_test:+.4f}: b=({(K2+G*K/Q+1)/dnp:.7f},{2*(K2-1)/dnp:.7f},{(K2-G*K/Q+1)/dnp:.7f}) a=({2*(K2-1)/dnp:.7f},{(K2-K/Q+1)/dnp:.7f})")
