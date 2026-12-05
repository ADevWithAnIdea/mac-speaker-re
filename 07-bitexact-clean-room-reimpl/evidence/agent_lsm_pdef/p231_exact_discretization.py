import sys, math
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

ps = oracle.get_box_params("AID37_general", "LSM")
b6 = 6144; b18 = 18*1024; P0 = 1034*1024
rdc, bl, mms_g, rms, kms = ps[b6+1]["val"], ps[b6+4]["val"], ps[b6+5]["val"], ps[b6+6]["val"], ps[b6+7]["val"]
rle2, le, le2 = ps[b6+15]["val"], ps[b6+16]["val"], ps[b6+17]["val"]
vfs = ps[P0+0]["val"]; rth_vc, tau_vc, rth_mag, tau_mag, t_amb = ps[b18+3]["val"], ps[b18+4]["val"], ps[b18+5]["val"], ps[b18+6]["val"], ps[b18+7]["val"]
t_soft = ps[P0+4]["val"]; dt = 256.0/48000.0; vrms2 = 0.5*(0.85*vfs)**2; mms = mms_g*1e-3; fs = 48000.0

obs = [
    (100, 62, 35, 152), (200, 62, 35, 154), (521, 62, 35, 180),
    (1000, 62, 35, 159), (2500, 62, 35, 165), (5000, 62, 35, 186),
    (8000, 62, 35, 222), (10000, 62, 35, 251), (12000, 62, 35, 282),
    (15000, 62, 35, 324), (18000, 62, 35, 359), (20000, 62, 35, 376),
    (5000, 62, 0, 178), (5000, 150, 0, 327),
]
yors = []
for f, leu, le2u, bs in obs:
    t = bs * dt
    yor = (t_soft - t_amb) / (rth_vc*(1-math.exp(-t/tau_vc)) + rth_mag*(1-math.exp(-t/tau_mag))) / vrms2
    yors.append((f, leu*1e-6, le2u*1e-6, yor))

# Wait! Check FOH (First-Order Hold / triangle hold) and ZOH and Simpson and R_dc(T) and 1-pole-cascaded models!
def mat_mul(A, B):
    n = len(A)
    return [[sum(A[i][k]*B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
def mat_exp(M, terms=25):
    n = len(M)
    res = [[1.0 if i==j else 0.0 for j in range(n)] for i in range(n)]
    term = [[1.0 if i==j else 0.0 for j in range(n)] for i in range(n)]
    for k in range(1, terms+1):
        term = mat_mul(term, M)
        term = [[x / k for x in row] for row in term]
        res = [[res[i][j] + term[i][j] for j in range(n)] for i in range(n)]
    return res
def solveN(M, rhs):
    n = len(M)
    A = [list(row) + [rhs[i]] for i, row in enumerate(M)]
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(A[r][i]))
        A[i], A[piv] = A[piv], A[i]
        for r in range(i+1, n):
            f = A[r][i] / A[i][i]
            for c in range(i, n+1): A[r][c] -= f * A[i][c]
    x = [0j]*n
    for i in range(n-1, -1, -1):
        x[i] = (A[i][n] - sum(A[i][c]*x[c] for c in range(i+1, n))) / A[i][i]
    return x

def build_zoh_foh(le_c, le2_c):
    d = 1.0 / fs
    if le2_c > 0:
        n = 4
        A = [[0,1,0,0], [-kms/mms,-rms/mms,bl/mms,0], [0,-bl/le_c,-(rdc+rle2)/le_c,rle2/le_c], [0,0,rle2/le2_c,-rle2/le2_c]]
        B = [0, 0, 1.0/le_c, 0]
    else:
        n = 3
        A = [[0,1,0], [-kms/mms,-rms/mms,bl/mms], [0,-bl/le_c,-rdc/le_c]]
        B = [0, 0, 1.0/le_c]
    # Augmented (n+2)x(n+2) for FOH: [A, B, 0; 0, 0, 1; 0, 0, 0] * d
    M = [[0.0]*(n+2) for _ in range(n+2)]
    for i in range(n):
        for j in range(n): M[i][j] = A[i][j] * d
        M[i][n] = B[i] * d
    M[n][n+1] = 1.0 # u_dot = (u[k+1]-u[k])/d, scaled by d -> 1.0
    E = mat_exp(M, 30)
    Ad = [[E[i][j] for j in range(n)] for i in range(n)]
    Bd0 = [E[i][n] for i in range(n)]    # ZOH B
    Bd1 = [E[i][n+1] for i in range(n)]  # FOH ramp term
    return n, Ad, Bd0, Bd1

cache = {}
def eval_ss(f, le_c, le2_c, mode):
    key = (le_c, le2_c)
    if key not in cache: cache[key] = build_zoh_foh(le_c, le2_c)
    n, Ad, Bd0, Bd1 = cache[key]
    z = complex(math.cos(2*math.pi*f/fs), math.sin(2*math.pi*f/fs))
    M = [[(z if i==j else 0j) - Ad[i][j] for j in range(n)] for i in range(n)]
    if mode == "zoh_adv":
        x = solveN(M, Bd0)
        return (x[2] * z).real
    elif mode == "zoh_mid":
        x = solveN(M, Bd0)
        return (x[2] * 0.5 * (1.0 + z)).real
    elif mode == "foh":
        # x[k+1] = Ad*x[k] + (Bd0 - Bd1)*u[k] + Bd1*u[k+1] -> X(z) = (zI-Ad)^-1 * ((Bd0-Bd1) + z*Bd1) U(z)
        rhs = [(Bd0[i] - Bd1[i]) + z * Bd1[i] for i in range(n)]
        x = solveN(M, rhs)
        return x[2].real
    elif mode == "foh_abs":
        rhs = [(Bd0[i] - Bd1[i]) + z * Bd1[i] for i in range(n)]
        x = solveN(M, rhs)
        return abs(x[2])
    elif mode == "zoh_abs":
        x = solveN(M, Bd0)
        return abs(x[2])
    elif mode == "zoh_i2r":
        x = solveN(M, Bd0)
        p = (abs(x[2])**2) * rdc
        if n == 4: p += (abs(x[2] - x[3])**2) * rle2
        return p
    elif mode == "foh_i2r":
        rhs = [(Bd0[i] - Bd1[i]) + z * Bd1[i] for i in range(n)]
        x = solveN(M, rhs)
        p = (abs(x[2])**2) * rdc
        if n == 4: p += (abs(x[2] - x[3])**2) * rle2
        return p

for mode in ("zoh_adv", "zoh_mid", "foh", "foh_abs", "zoh_abs", "zoh_i2r", "foh_i2r"):
    errs = [(eval_ss(f, le_c, le2_c, mode) - yor)/yor for f, le_c, le2_c, yor in yors]
    rms_e = math.sqrt(sum(e*e for e in errs)/len(errs))
    max_e = max(abs(e) for e in errs)
    print(f"  {mode:10s}: rms={100*rms_e:5.2f}% max={100*max_e:5.2f}% [1k:{100*errs[3]:+5.2f}% 2.5k:{100*errs[4]:+5.2f}% 5k:{100*errs[5]:+5.2f}% 10k:{100*errs[7]:+5.2f}% 20k:{100*errs[11]:+5.2f}% 5k150:{100*errs[13]:+5.2f}%]")
