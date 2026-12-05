import sys, array, struct, math
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

c1 = u2f(0x3f818043)
c3 = u2f(0x3e1d1a80)

def design_3pt_d(freq, dB, Q, sr):
    w0 = 2.0 * math.pi * freq / sr
    G  = 10.0 ** (dB / 20.0)
    sig = w0 / (2.0 * Q)
    a1 = -2.0 * math.exp(-sig) * math.cos(math.sqrt(w0*w0 - sig*sig))
    a2 = math.exp(-2.0 * sig)
    s32 = math.sqrt(3.0) * 0.5
    r1 = 1.0 + 0.5*a1 - 0.5*a2; i1 = s32*(a1 + a2)
    r2 = 1.0 - 0.5*a1 - 0.5*a2; i2 = s32*(a1 - a2)
    A1 = r1*r1 + i1*i1; A2 = r2*r2 + i2*i2
    w1 = math.pi/3.0; w2 = 2.0*math.pi/3.0
    d1 = w0*w0 - w1*w1; d2 = w0*w0 - w2*w2
    n1 = w0*w1*G/Q; k1 = w0*w1/Q
    n2 = w0*w2*G/Q; k2 = w0*w2/Q
    h1_sq = (d1*d1 + n1*n1) / (d1*d1 + k1*k1)
    h2_sq = (d2*d2 + n2*n2) / (d2*d2 + k2*k2)
    s0 = 1.0 + a1 + a2
    M0 = s0*s0; M1 = A1*h1_sq; M2 = A2*h2_sq
    B1 = M0 - 2.0*M1 + 2.0*M2
    B2 = 2.0*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2
    sB1 = math.sqrt(B1)
    W = 0.5*(s0 + sB1); b1 = 0.5*(s0 - sB1)
    b0 = 0.5*(W + math.sqrt(W*W + B2)); b2 = W - b0
    post = (b0, b1, b2, a1, a2)
    pre  = (1.0/b0, a1/b0, a2/b0, b1/b0, b2/b0)
    return pre, post

def run_biquad_d(x, c):
    b0, b1, b2, a1, a2 = c
    z1 = z2 = 0.0
    y = [0.0]*len(x)
    for n, xi in enumerate(x):
        yi = b0*xi + z1
        z1 = b1*xi - a1*yi + z2
        z2 = b2*xi - a2*yi
        y[n] = yi
    return y

box = "ControlFreakHF"
x = array.array("f", [0.0]*(2*512))
x[2*100] = 1.0

for freq, dB, Q in [(10000.0, 12.0, 1.0), (10000.0, 6.0, 1.0), (5000.0, 12.0, 1.0), (10000.0, 12.0, 2.0)]:
    ov = [(box, 1, 0), (box, 14, 0), (box, 16, 1), (box, 10, 1), (box, 17, 0.0),
          (box, 18, freq), (box, 19, dB), (box, 20, Q)]
    y_or = oracle.run_box(box, x, 2, block_size=512, overrides=ov)
    pre, post = design_3pt_d(freq, dB, Q, 48000.0)
    # Run double model!
    u = run_biquad_d([1.0 if i==100 else 0.0 for i in range(130)], pre)
    v = [ui*(c1 - c3*ui*ui) for ui in u]
    y_m = run_biquad_d(v, post)
    diffs = [y_or[2*(100+k)] - y_m[100+k] for k in range(10)]
    maxd = max(abs(d) for d in diffs)
    print(f"f={freq:6.0f} dB={dB:4.1f} Q={Q:3.1f}: max_diff={maxd:.3e} | diffs[0..5]={[f'{d:+.2e}' for d in diffs[:6]]}")
    # Also check exact y_or[100] vs y_m[100] -> implied b0_pre!
    b0_imp = math.sqrt((c1 - y_or[2*100]) / c3)
    print(f"   b0_pre: model={pre[0]:.9f}, oracle_implied={b0_imp:.9f}, diff={b0_imp - pre[0]:+.3e}")
    # Also check: what is b0_post_imp = 1/b0_imp?
    print(f"   b0_post: model={post[0]:.9f}, oracle_implied={1.0/b0_imp:.9f}, diff={1.0/b0_imp - post[0]:+.3e}")
