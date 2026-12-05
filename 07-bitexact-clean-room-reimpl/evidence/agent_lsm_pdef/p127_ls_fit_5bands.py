import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages import stage10b_lsm_pdef as s10b

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0; N = 4096
ov_p = [("LSM",1048580,1.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0),("LSM",1048590,0.0)]

# Build 320-tap filterbank to do EXACT 5-band least-squares fit of Oracle output y_or[b] = sum_b g_b * u_band[b]!
ks = [1, 3, 4, 6, 13]
W = [[0.0]*161 for _ in range(5)]
for k in range(161):
    if k <= ks[0]: W[0][k] = 1.0
    elif k >= ks[4]: W[4][k] = 1.0
    else:
        for b in range(4):
            if ks[b] <= k <= ks[b+1]:
                t = (k - ks[b]) / float(ks[b+1] - ks[b])
                W[b][k] = 0.5*(1.0 + math.cos(math.pi*t))
                W[b+1][k] = 0.5*(1.0 - math.cos(math.pi*t))
                break
H = []
for b in range(5):
    hb = []
    for lag in range(-159, 161):
        s = W[b][0] + W[b][160]*(-1.0 if (lag & 1) else 1.0)
        for k in range(1, 160): s += 2.0*W[b][k]*math.cos(2.0*math.pi*k*lag/320.0)
        hb.append(s/320.0)
    H.append(hb)

def solve_5x5(A, b):
    M = [A[i][:] + [b[i]] for i in range(5)]
    for i in range(5):
        piv = max(range(i,5), key=lambda r: abs(M[r][i]))
        M[i], M[piv] = M[piv], M[i]
        if abs(M[i][i]) < 1e-18: continue
        for r in range(i+1, 5):
            f = M[r][i]/M[i][i]
            for c in range(i, 6): M[r][c] -= f*M[i][c]
    x = [0.0]*5
    for i in range(4, -1, -1):
        if abs(M[i][i]) < 1e-18: x[i] = 1.0; continue
        x[i] = (M[i][5] - sum(M[i][c]*x[c] for c in range(i+1,5))) / M[i][i]
    return x

def fit_gains(x_in, y_sig, blk, k0=160, k1=256):
    # fit y_sig[blk*256 + k] = sum_b g_b * u_band[b][blk*256 + k] over k in [k0..k1)
    A = [[0.0]*5 for _ in range(5)]
    rhs = [0.0]*5
    for k in range(k0, k1):
        t_out = blk*256 + k
        bi = t_out - 352
        u = [0.0]*5
        for b in range(5):
            s = 0.0
            for lag in range(-159, 161):
                ii = bi + lag
                if 0 <= ii < len(x_in): s += x_in[ii] * H[b][lag+159]
            u[b] = s
        yv = y_sig[t_out]
        for i in range(5):
            rhs[i] += u[i]*yv
            for j in range(5): A[i][j] += u[i]*u[j]
    # tiny ridge for unexcited bands
    for i in range(5): A[i][i] += 1e-12; rhs[i] += 1e-12
    return solve_5x5(A, rhs)

# Test 1: PeakOnly 1.8*cos450 + 0.2*cos900 (start=512)
x1 = array('f', [0.0]*(4*N))
x1_ch0 = [0.0]*N
for i in range(512, N):
    v = 1.8*math.cos(2*math.pi*450.0*(i-512)/fs) + 0.2*math.cos(2*math.pi*900.0*(i-512)/fs)
    x1[4*i] = v; x1_ch0[i] = v
yo1 = oracle.run_box("LSM", x1, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_p)[0::4]
yp1 = s10b.Stage10bLSMPdef.from_lsm_params(params, overrides=ov_p).process_interleaved(x1, block_size=256)[0::4]
print("=== PeakOnly (1.8*cos450 + 0.2*cos900, start=512): LS-fitted gains on [160..256) ===")
for blk in [2, 3, 4, 5, 6]:
    go = fit_gains(x1_ch0, yo1, blk)
    gp = fit_gains(x1_ch0, yp1, blk)
    print(f"  b{blk} OR: " + " ".join(f"{v:.5f}" for v in go))
    print(f"  b{blk} PR: " + " ".join(f"{v:.5f}" for v in gp))

# Test 2: PeakOnly 0.9*sin450 + 0.9*sin900 (start=0)
x2 = array('f', [0.0]*(4*N))
x2_ch0 = [0.0]*N
for i in range(N):
    v = 0.9*math.sin(2*math.pi*450.0*i/fs) + 0.9*math.sin(2*math.pi*900.0*i/fs)
    x2[4*i] = v; x2_ch0[i] = v
yo2 = oracle.run_box("LSM", x2, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_p)[0::4]
yp2 = s10b.Stage10bLSMPdef.from_lsm_params(params, overrides=ov_p).process_interleaved(x2, block_size=256)[0::4]
print("\n=== PeakOnly (0.9*sin450 + 0.9*sin900, start=0): LS-fitted gains on [160..256) ===")
for blk in [0, 1, 2, 3]:
    go = fit_gains(x2_ch0, yo2, blk)
    gp = fit_gains(x2_ch0, yp2, blk)
    print(f"  b{blk} OR: " + " ".join(f"{v:.5f}" for v in go))
    print(f"  b{blk} PR: " + " ".join(f"{v:.5f}" for v in gp))
