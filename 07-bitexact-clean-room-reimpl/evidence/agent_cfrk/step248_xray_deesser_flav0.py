"""Direct 0-ULP X-ray of DeEsser H_post and H_pre separately using sat_flavor=0 (hard clip at +-1)."""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]

def u2f(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u))[0]

box = "ControlFreakHF"
sf = u2f(0x3f800008)

def prony_biquad(h):
    # h[k] + a1*h[k-1] + a2*h[k-2] = 0 for k >= 3
    # Solve 2x2 using k=3,4 (and check k=5..15!)
    # h[2]*a1 + h[1]*a2 = -h[3]
    # h[3]*a1 + h[2]*a2 = -h[4]
    det = h[2]*h[2] - h[1]*h[3]
    a1 = (-h[3]*h[2] + h[4]*h[1]) / det
    a2 = (-h[4]*h[2] + h[3]*h[3]) / det
    b0 = h[0]
    b1 = h[1] + a1*h[0]
    b2 = h[2] + a1*h[1] + a2*h[0]
    return [b0, b1, b2, a1, a2]

def design_3pt_tone3(f0, dB, Q, sr):
    # Tone3 formula with Qp = Q
    w0 = 2.0 * math.pi * f0 / sr
    G = 10.0 ** (dB / 20.0)
    sig = w0 / (2.0 * Q)
    a1 = -2.0 * math.exp(-sig) * math.cos(math.sqrt(w0*w0 - sig*sig))
    a2 = math.exp(-2.0 * sig)
    s32 = math.sqrt(3.0) * 0.5
    r1 = 1.0 + 0.5*a1 - 0.5*a2; i1 = s32*(a1 + a2)
    r2 = 1.0 - 0.5*a1 - 0.5*a2; i2 = s32*(a1 - a2)
    A1 = r1*r1 + i1*i1; A2 = r2*r2 + i2*i2
    w1, w2 = math.pi/3.0, 2.0*math.pi/3.0
    d1, d2 = w0*w0 - w1*w1, w0*w0 - w2*w2
    n1, k1 = w0*w1*G/Q, w0*w1/Q
    n2, k2 = w0*w2*G/Q, w0*w2/Q
    h1_sq = (d1*d1 + n1*n1) / (d1*d1 + k1*k1)
    h2_sq = (d2*d2 + n2*n2) / (d2*d2 + k2*k2)
    s0 = 1.0 + a1 + a2
    M0, M1, M2 = s0*s0, A1*h1_sq, A2*h2_sq
    B1 = M0 - 2.0*M1 + 2.0*M2
    B2 = 2.0*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2
    sB1 = math.sqrt(B1)
    W = 0.5*(s0 + sB1); b1 = 0.5*(s0 - sB1)
    b0 = 0.5*(W + math.sqrt(W*W + B2)); b2 = W - b0
    return [b0, b1, b2, a1, a2]

for freq, dB, Q in [(10000.0, 12.0, 1.0), (5000.0, 12.0, 1.0), (10000.0, 6.0, 2.0)]:
    ov = [(box,1,0),(box,14,0),(box,16,1),(box,10,0),(box,17,40.0),(box,18,freq),(box,19,dB),(box,20,Q)]
    def run_imp(A, bs=1):
        x = array.array("f", [0.0]*(2*64))
        x[2*10] = A
        y = oracle.run_box(box, x, 2, block_size=bs, overrides=ov)
        return [y[2*(10+k)] for k in range(25)]

    ref3 = design_3pt_tone3(freq, dB, Q, 48000.0)
    b0_pre_est = 1.0 / ref3[0]
    A_clip_est = 1.0 / (sf * b0_pre_est)
    # Use two clipped amplitudes A1 = 1.1*A_clip, A2 = 1.3*A_clip (Wait: check u[1] doesn't clip!)
    # Better: A_lin = 0.5*A_clip (unclipped!), A_hi = 1.25*A_clip (only u[0] clips!)
    # Even better: use TWO clipped amplitudes A1 = 1.15*A_clip, A2 = 1.25*A_clip so the clip value 1.0 CANCELS:
    #   (y(A2) - (A2/A_lin)*y(A_lin)) - (y(A1) - (A1/A_lin)*y(A_lin))
    #   = -(A2 - A1) * b0_pre * h_post[k]!
    # And we know h_post[0] * b0_pre == 1.0 (from y_lin[0] = A_lin!), so dividing by res[0] gives h_post[k] / h_post[0] EXACTLY!!
    A_lin = 0.5 * A_clip_est
    A1 = 1.05 * A_clip_est
    A2 = 2.1 * A_clip_est
    yl = run_imp(A_lin, bs=1)
    y1 = run_imp(A1, bs=1)
    y2 = run_imp(A2, bs=1)
    # Wait: bisect exact A_clip using binary search on y[0] != A (using exact bit equality!)
    lo, hi = A_clip_est * 0.999, A_clip_est * 1.001
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        ym = run_imp(mid, bs=1)
        if abs(ym[0] - mid) > 1e-7 * mid:
            hi = mid
        else:
            lo = mid
    A_clip = 0.5 * (lo + hi)
    b0_pre_meas = 1.0 / (A_clip * sf)
    b0_post_meas = 1.0 / b0_pre_meas

    # Compute h_post[k] from (y2 - (A2/A_lin)*yl) - (y1 - (A1/A_lin)*yl)
    d_clip = [(y2[k] - (A2/A_lin)*yl[k]) - (y1[k] - (A1/A_lin)*yl[k]) for k in range(20)]
    # Wait: check y1[0] - A1 == (1.0 - A1*sf*b0_pre)/sf * b0_post -> d_clip[0] = -(A2 - A1) * b0_pre * b0_post = -(A2 - A1)!
    h_post = [d_clip[k] / (-(A2 - A1) * b0_pre_meas) for k in range(20)]
    p = prony_biquad(h_post)
    # Verify recurrence residual on k=5..15
    rec_err = max(abs(h_post[k] + p[3]*h_post[k-1] + p[4]*h_post[k-2]) for k in range(5, 16))
    print(f"\n=== f={freq:.0f} Hz, dB={dB:.1f}, Q={Q:.1f} (rec_err={rec_err:.2e}, A_clip={A_clip:.9f}) ===")
    names = ["b0", "b1", "b2", "a1", "a2"]
    for i in range(5):
        u_m, u_r = f2u(p[i]), f2u(ref3[i])
        print(f"  {names[i]}: meas={p[i]:+.10f} (0x{u_m:08x}) | 3pt={ref3[i]:+.10f} (0x{u_r:08x}) | du={u_m-u_r:+4d} diff={p[i]-ref3[i]:+.3e}")
    # Also check DC gain and exact gain at w=w0, w=pi/3, w=2*pi/3, w=pi!
    def mag_sq(c, w):
        b0,b1,b2,a1,a2 = c
        nr = b0 + b1*math.cos(w) + b2*math.cos(2*w)
        ni = -b1*math.sin(w) - b2*math.sin(2*w)
        dr = 1.0 + a1*math.cos(w) + a2*math.cos(2*w)
        di = -a1*math.sin(w) - a2*math.sin(2*w)
        return (nr*nr + ni*ni) / (dr*dr + di*di)
    w0 = 2.0*math.pi*freq/48000.0
    for lbl, w in [("0", 0.0), ("pi/3", math.pi/3), ("w0", w0), ("2pi/3", 2*math.pi/3), ("pi", math.pi)]:
        m_meas = math.sqrt(mag_sq(p, w))
        m_3pt  = math.sqrt(mag_sq(ref3, w))
        print(f"  |H({lbl:5s})|: meas={m_meas:.9f}  3pt={m_3pt:.9f}  diff={m_meas-m_3pt:+.3e}")
