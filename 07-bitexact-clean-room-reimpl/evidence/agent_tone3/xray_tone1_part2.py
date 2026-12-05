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

# 1. Check bs = 8, 9, 10, 12, 15, 16 on quiet impulse!
print("=== 1. Quiet impulse gain vs bs = 4..16 ===")
N = 4096 + 512
imp = array.array('f', [0.0]) * (N * 2)
imp[4096*2] = 1e-4; imp[4096*2 + 1] = 1e-4
for bs in [3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16]:
    out = oracle.run_box('Tone1', imp, in_ch=2, block_size=bs, overrides=solo1)
    h512 = [out[(4096+i)*2] / 1e-4 for i in range(512)]
    re = sum(h512[n]*math.cos(w0*n) for n in range(512))
    im = sum(-h512[n]*math.sin(w0*n) for n in range(512))
    print(f"  bs={bs:2d}: |H(f0)|={20*math.log10(math.hypot(re,im)):+.6f} dB  h[0]={h512[0]:.9f}")

# 2. Stereo summing law: L=R vs L only vs L=-R (anti-phase!) at in_pk = -18 dBFS, bs=512 & bs=1!
print("\n=== 2. Stereo sidechain summing law (in_pk=-18 dBFS, bs=512) ===")
N2 = 48000
amp = 10.0**(-18.0/20.0)
for label, gl, gr in [("L=R (in-phase)", 1.0, 1.0), ("L only (R=0)", 1.0, 0.0), ("L=-R (out-of-phase)", 1.0, -1.0), ("L=0.707, R=0.707", 0.70710678, 0.70710678)]:
    x = array.array('f', [0.0]) * (N2 * 2)
    for n in range(N2):
        v = amp * math.sin(w0 * n)
        x[2*n] = gl*v; x[2*n+1] = gr*v
    out = oracle.run_box('Tone1', x, in_ch=2, block_size=512, overrides=solo1)
    s_in = sum(x[2*n]**2 for n in range(N2-8192, N2))
    s_out = sum(out[2*n]**2 for n in range(N2-8192, N2))
    print(f"  {label:22s}: gain_L = {10*math.log10(s_out/s_in):+.6f} dB")

# 3. EXACT AUDIO FILTER SHAPE AT FULL -6 dB CUT!
# Drive steady-state -6 dBFS sine at f0 on L+R (locks gain at -6 dB clamp), AND inject a tiny 1e-4 impulse at frame 40960!
# Subtract the response WITHOUT the impulse -> exact linear impulse response of the audio filter at G = -6 dB!
print("\n=== 3. Exact audio filter impulse response at full -6 dB cut (bs=1 and bs=512) ===")
amp_drive = 10.0**(-6.0/20.0)
x0 = array.array('f', [0.0]) * (N2 * 2)
for n in range(N2):
    v = amp_drive * math.sin(w0 * n)
    x0[2*n] = v; x0[2*n+1] = v
x1 = array.array('f', x0)
x1[40960*2] += 1e-4  # tiny probe on L only!
for bs in [1, 512]:
    y0 = oracle.run_box('Tone1', x0, in_ch=2, block_size=bs, overrides=solo1)
    y1 = oracle.run_box('Tone1', x1, in_ch=2, block_size=bs, overrides=solo1)
    h = [(y1[(40960+i)*2] - y0[(40960+i)*2]) / 1e-4 for i in range(64)]
    # Fit 2nd-order biquad (b0,b1,b2,a1,a2) from h[0..40]!
    s11=s12=s22=r1=r2=0.0
    for n in range(3, 40):
        u1, u2, y = -h[n-1], -h[n-2], h[n]
        s11+=u1*u1; s12+=u1*u2; s22+=u2*u2; r1+=u1*y; r2+=u2*y
    det = s11*s22 - s12*s12
    a1 = (s22*r1 - s12*r2)/det; a2 = (s11*r2 - s12*r1)/det
    b0 = h[0]; b1 = h[1] + a1*h[0]; b2 = h[2] + a1*h[1] + a2*h[0]
    # Check fit residual!
    res = max(abs(h[n] + a1*h[n-1] + a2*h[n-2]) for n in range(3, 40))
    # Compare with:
    # (A) Parallel RBJ BP: y = x + (G-1)*BP(f0, Q), where G = 10^(-6/20) = 0.501187
    al = math.sin(w0)/(2*Q); d_rbj = 1+al
    a1_bp = -2*math.cos(w0)/d_rbj; a2_bp = (1-al)/d_rbj
    # (B) Constant-Q RBJ peaking EQ at g=-6 dB: A = 10^(-6/40), al_p = al/A, d_pk = 1 + al/A
    A_pk = 10.0**(-6.0/40.0); d_pk = 1 + al/A_pk
    a1_pk = -2*math.cos(w0)/d_pk; a2_pk = (1 - al/A_pk)/d_pk
    print(f"  bs={bs:3d}: b=({b0:.7f}, {b1:.7f}, {b2:.7f}) a=({a1:.7f}, {a2:.7f}) [res={res:.2e}]")
    if bs == 1:
        print(f"  Ref Parallel BP: a1={a1_bp:.7f}, a2={a2_bp:.7f}")
        print(f"  Ref RBJ Peak-6 : a1={a1_pk:.7f}, a2={a2_pk:.7f}")
