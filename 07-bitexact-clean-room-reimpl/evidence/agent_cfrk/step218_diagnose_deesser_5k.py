import sys, array, struct, math
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

c1, c3, sf = u2f(0x3f818043), u2f(0x3e1d1a7f), 1.0 + 1e-6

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
    return [b0, b1, b2, a1, a2]

def run_pair(post, A, N=40):
    b0, b1, b2, a1, a2 = post
    pre = [1.0/b0, a1/b0, a2/b0, b1/b0, b2/b0]
    z1 = z2 = 0.0; u = [0.0]*N
    for n in range(N):
        xi = A if n == 0 else 0.0
        yi = pre[0]*xi + z1; z1 = pre[1]*xi - pre[3]*yi + z2; z2 = pre[2]*xi - pre[4]*yi
        u[n] = yi
    v = [((ui*sf)*(c1 - c3*(ui*sf)**2))/sf for ui in u]
    z1 = z2 = 0.0; y = [0.0]*N
    for n in range(N):
        xi = v[n]
        yi = b0*xi + z1; z1 = b1*xi - a1*yi + z2; z2 = b2*xi - a2*yi
        y[n] = yi
    return y

box = "ControlFreakHF"
for freq in [5000.0, 10000.0]:
    post0 = design_3pt_d(freq, 12.0, 1.0, 48000.0)
    # Get oracle at A = 2.0 (4x bigger cubic signal, still unclipped!)
    x = array.array("f", [0.0]*(2*512)); x[2*100] = 2.0
    ov = [(box,1,0),(box,14,0),(box,16,1),(box,10,1),(box,17,12.0),(box,18,freq),(box,19,12.0),(box,20,1.0)]
    yo = oracle.run_box(box, x, 2, block_size=512, overrides=ov)
    y_ref = [yo[2*(100+k)] for k in range(30)]
    # Gauss-Newton for 5 coeffs of post!
    p = list(post0)
    for it in range(10):
        y0 = run_pair(p, 2.0, 30)
        r = [y_ref[k] - y0[k] for k in range(30)]
        J = [[0.0]*5 for _ in range(30)]
        eps = 1e-7
        for j in range(5):
            p2 = list(p); p2[j] += eps
            y2 = run_pair(p2, 2.0, 30)
            for k in range(30): J[k][j] = (y2[k] - y0[k]) / eps
        # Solve J^T J dp = J^T r
        A = [[sum(J[k][i]*J[k][j] for k in range(30)) for j in range(5)] for i in range(5)]
        b = [sum(J[k][i]*r[k] for k in range(30)) for i in range(5)]
        for i in range(5):
            piv = max(range(i,5), key=lambda rr: abs(A[rr][i]))
            A[i], A[piv] = A[piv], A[i]; b[i], b[piv] = b[piv], b[i]
            for rr in range(i+1,5):
                f = A[rr][i]/A[i][i]
                for c in range(i,5): A[rr][c] -= f*A[i][c]
                b[rr] -= f*b[i]
        dp = [0.0]*5
        for i in range(4,-1,-1):
            dp[i] = (b[i] - sum(A[i][c]*dp[c] for c in range(i+1,5))) / A[i][i]
            p[i] += dp[i]
    yf = run_pair(p, 2.0, 30)
    maxr = max(abs(y_ref[k]-yf[k]) for k in range(30))
    print(f"\n=== f={freq:.0f} Hz (post fit max_res={maxr:.2e}) ===")
    names = ["b0","b1","b2","a1","a2"]
    for i in range(5):
        print(f"  {names[i]}: 3pt={post0[i]:+.10f}  fit={p[i]:+.10f}  diff={p[i]-post0[i]:+.3e}  (ratio={p[i]/post0[i]:.9f})")
    # Check DC gain (b0+b1+b2)/(1+a1+a2)!
    dc0 = (post0[0]+post0[1]+post0[2])/(1+post0[3]+post0[4])
    dcf = (p[0]+p[1]+p[2])/(1+p[3]+p[4])
    print(f"  DC gain: 3pt={dc0:.10f}  fit={dcf:.10f}")
