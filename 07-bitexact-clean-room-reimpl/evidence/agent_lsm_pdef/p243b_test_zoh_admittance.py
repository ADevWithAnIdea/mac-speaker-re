import sys, math, cmath, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
ps = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(ps)
cfg0 = st0.cfg_c.ch[0]

tmod = 6144
rdc = ps[tmod+1]["val"]; bl = ps[tmod+4]["val"]; mms = ps[tmod+5]["val"]*1e-3
rms = ps[tmod+6]["val"]; kms = ps[tmod+7]["val"]
rle2 = ps[tmod+15]["val"]; le = ps[tmod+16]["val"]; le2 = ps[tmod+17]["val"]

dt = 256.0 / SR
a_vc = math.exp(-dt / cfg0.tau_vc)
a_mg = math.exp(-dt / cfg0.tau_mag)
def temp_at_block(P_watts, b):
    t1 = t2 = 0.0
    for _ in range(b):
        t1 = a_vc * t1 + (1.0 - a_vc) * cfg0.rth_vc * P_watts
        t2 = a_mg * t2 + (1.0 - a_mg) * cfg0.rth_mag * P_watts
    return cfg0.ambient_c + t1 + t2

def infer_P_for_bsoft(b_soft):
    lo, hi = 0.01, 100.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if temp_at_block(mid, b_soft) < cfg0.temp_soft_limit: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

# Build continuous 4-state ODE for speaker electrical+mechanical+LR2 model:
# States: x = [i_vc, i_L2, v_cone, x_cone]
# Equations:
#   Le * di_vc/dt = V - Rdc*i_vc - Bl*v_cone - Rle2*(i_vc - i_L2)
#   Le2 * di_L2/dt = Rle2*(i_vc - i_L2)
#   Mms * dv_cone/dt = Bl*i_vc - Rms*v_cone - Kms*x_cone
#   dx_cone/dt = v_cone
def matmul(A, B):
    n = len(A)
    return [[sum(A[i][k]*B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

def matadd(A, B, s=1.0):
    n = len(A)
    return [[A[i][j] + s*B[i][j] for j in range(n)] for i in range(n)]

def expm_pade(M):
    # Simple scaling & squaring + Taylor (12 terms, accurate to 1e-15!)
    n = len(M)
    norm = max(sum(abs(x) for x in row) for row in M)
    k = max(0, int(math.ceil(math.log2(max(norm, 1e-12)))) + 2)
    A = [[x / (2**k) for x in row] for row in M]
    res = [[1.0 if i==j else 0.0 for j in range(n)] for i in range(n)]
    term = [[1.0 if i==j else 0.0 for j in range(n)] for i in range(n)]
    for m in range(1, 16):
        term = [[x / m for x in row] for row in matmul(term, A)]
        res = matadd(res, term)
    for _ in range(k):
        res = matmul(res, res)
    return res

def solve_lin(A, b):
    # Gaussian elimination
    n = len(b)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[piv] = M[piv], M[i]
        for r in range(i+1, n):
            f = M[r][i] / M[i][i]
            for c in range(i, n+1): M[r][c] -= f * M[i][c]
    x = [0.0]*n
    for i in range(n-1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][c]*x[c] for c in range(i+1, n))) / M[i][i]
    return x

def build_zoh(fs=SR, _le=le, _le2=le2, _rle2=rle2):
    A = [
        [-(rdc + _rle2)/_le,  _rle2/_le,   -bl/_le,   0.0],
        [_rle2/_le2,         -_rle2/_le2,   0.0,      0.0],
        [bl/mms,              0.0,         -rms/mms, -kms/mms],
        [0.0,                 0.0,          1.0,      0.0],
    ]
    B = [1.0/_le, 0.0, 0.0, 0.0]
    dt1 = 1.0 / fs
    Ad = expm_pade([[x*dt1 for x in row] for row in A])
    # Bd = A^{-1} (Ad - I) B
    rhs = [sum((Ad[i][j] - (1.0 if i==j else 0.0))*B[j] for j in range(4)) for i in range(4)]
    Bd = solve_lin(A, rhs)
    return Ad, Bd

Ad, Bd = build_zoh()

def Y_zoh_at(f):
    # Solve (z I - Ad) X = Bd -> X[0] = I_vc / V, X[1] = I_L2 / V
    z = cmath.exp(1j * 2*math.pi*f / SR)
    M = [[(z if i==j else 0.0) - Ad[i][j] for j in range(4)] + [Bd[i]] for i in range(4)]
    for i in range(4):
        piv = max(range(i, 4), key=lambda r: abs(M[r][i]))
        M[i], M[piv] = M[piv], M[i]
        for r in range(i+1, 4):
            fac = M[r][i] / M[i][i]
            for c in range(i, 5): M[r][c] -= fac * M[i][c]
    X = [0j]*4
    for i in range(3, -1, -1):
        X[i] = (M[i][4] - sum(M[i][c]*X[c] for c in range(i+1, 4))) / M[i][i]
    # Note: in discrete time, if y[n] = x[n+1] (no 1-sample lag) -> multiply by z!
    return X[0], X[0]*z, X[1]

# Also check Matched-Z / 1-pole ZOH on RL only + bilinear mechanical!
vfs = cfg0.volts_full_scale
Vrms2 = 0.5 * (0.85 * vfs)**2
pts = [(100,152),(200,154),(521,180),(1000,159),(2500,165),(5000,186),(8000,222),(10000,251),(12000,282),(15000,324),(18000,359),(20000,376)]
Y_or = {f: infer_P_for_bsoft(bs) / Vrms2 for f, bs in pts}

print("=== 1. ZOH STATE-SPACE ADMITTANCE MODELS vs ORACLE Y_or (ABSOLUTE S!) ===")
print(f"{'freq':>6s} {'Y_or':>8s} | {'Re(Xz)':>8s} {'|X|^2Rdc':>8s} {'|X|^2R+2':>8s} {'|X|':>8s} {'Re(X)':>8s}")
errs = {k: 0.0 for k in ["Re(Xz)", "|X|^2*Rdc", "|X|^2*(R+Re2)", "|X|", "Re(X)"]}
for f, bs in pts:
    x0, x0z, x1 = Y_zoh_at(f)
    # Power in Rdc + Rle2: |i_vc|^2*Rdc + |i_vc - i_L2|^2*Rle2
    p_res = (abs(x0)**2)*rdc + (abs(x0 - x1)**2)*rle2
    p_rdc = (abs(x0)**2)*rdc
    vals = {"Re(Xz)": x0z.real, "|X|^2*Rdc": p_rdc, "|X|^2*(R+Re2)": p_res, "|X|": abs(x0), "Re(X)": x0.real}
    for k, v in vals.items():
        errs[k] += (v - Y_or[f])**2
    print(f"{f:6d} {Y_or[f]:8.4f} | {x0z.real:8.4f} {p_rdc:8.4f} {p_res:8.4f} {abs(x0):8.4f} {x0.real:8.4f}")

print("\n  Absolute RMSE (in Siemens) vs Oracle Y_or:")
for k in sorted(errs, key=lambda x: errs[x]):
    print(f"    {k:16s}: RMSE = {math.sqrt(errs[k]/len(pts)):.5f}")

# 2. Measure 2-tone (200Hz + 15kHz) at amp=0.85/sqrt(2) AND Le/RLe2 overrides at amp=0.85!
def measure_bsoft(sig_fn, extra_ovs=(), N_blk=600):
    N = N_blk * 256; z = [0.0]*N
    x0 = [sig_fn(n) for n in range(N)]
    inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", z), array.array("f", z)])
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048584,1.0)] + list(extra_ovs)
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    for b in range(5, N_blk):
        i0, i1 = b*256, (b+1)*256
        ru = math.sqrt(sum(yu[k]**2 for k in range(i0,i1))/256)
        ro = math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/256)
        if ro / max(ru, 1e-12) < 0.998:
            return b
    return -1

print("\n=== 2. 2-TONE (200Hz + 15kHz) AT amp=0.85/sqrt(2) & RLe2/Le OVERRIDES AT amp=0.85 ===")
a2 = 0.85 / math.sqrt(2.0)
b_200 = measure_bsoft(lambda n: a2*math.sin(2*math.pi*200*n/SR), N_blk=500)
b_15k = measure_bsoft(lambda n: a2*math.sin(2*math.pi*15000*n/SR), N_blk=900)
b_mix = measure_bsoft(lambda n: a2*math.sin(2*math.pi*200*n/SR) + a2*math.sin(2*math.pi*15000*n/SR), N_blk=500)
p_200 = infer_P_for_bsoft(b_200); p_15k = infer_P_for_bsoft(b_15k); p_mix = infer_P_for_bsoft(b_mix)
print(f"  200Hz(0.601) alone: b={b_200} -> P={p_200:.4f} W")
print(f"  15kHz(0.601) alone: b={b_15k} -> P={p_15k:.4f} W")
print(f"  SUM  (200+15k)    : b={b_mix} -> P={p_mix:.4f} W | P_200+P_15k={p_200+p_15k:.4f} W (ratio={p_mix/(p_200+p_15k):.4f})")

b_rle100 = measure_bsoft(lambda n: 0.85*math.sin(2*math.pi*15000*n/SR), [("LSM", tmod+15, 100.0)], N_blk=600)
b_le0    = measure_bsoft(lambda n: 0.85*math.sin(2*math.pi*15000*n/SR), [("LSM", tmod+16, 0.0), ("LSM", tmod+17, 0.0)], N_blk=400)
b_en0    = measure_bsoft(lambda n: 0.85*math.sin(2*math.pi*15000*n/SR), [("LSM", tmod+13, 0.0)], N_blk=400)
print(f"  15kHz(0.85): stock b=324 | RLe2=100 -> b={b_rle100} | Le=0,Le2=0 -> b={b_le0} | enLR2=0 -> b={b_en0}")
