import array, ctypes, math, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
lib = ctypes.CDLL(str(SCRATCH / "libp227_diag.dylib"))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p227.argtypes = [ctypes.c_int, ctypes.c_int]
lib.get_p227.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double)]

SR = 48000; dt4k = 4096.0/SR
def bspline3(u):
    a = abs(u)
    if a < 1.0: return 2.0/3.0 - a*a + 0.5*a*a*a
    if a < 2.0: t = 2.0 - a; return t*t*t/6.0
    return 0.0
def pwl(L):
    if L <= -29.0: return 8.0
    if L <= -12.0: return -(8.0/17.0)*(L+12.0)
    return -(2.0/12.0)*(L+12.0)
def eval_bs(L):
    k0 = math.floor((L+12.0)/5.5)
    return sum(pwl(-12.0+5.5*k)*bspline3((L-(-12.0+5.5*k))/5.5) for k in range(k0-1, k0+3))
def inv_bs(gdb):
    lo, hi = -45.0, 20.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if eval_bs(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

bin_p = [10.0**((-70.0 + 0.1*j + 0.691)/10.0) for j in range(701)]
def l2bin(L):
    b = int(round((L + 70.0) * 10.0))
    return 0 if b < 0 else (700 if b > 700 else b)

print("=== 1. EXACT STEP-UP tau_ex(k) ON p255 Sec 3 (-24 -> -20, p28=-26) ===")
a24 = 10.0**(-24.0/20.0); a20 = 10.0**(-20.0/20.0)
x = array.array("f", [0.0]*(2*135*4096))
for i in range(135*4096):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*(a24 if i < 100*4096 else a20)
    x[2*i] = x[2*i+1] = s
yo = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -26.0)])

# Extract exact L_m(k) and L_g(k)
nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
lib.set_p227(1, 0)
st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -26.0, 3.0, 0.0, 0.0, 0)
lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
lib.norm_destroy(st)
buf = (ctypes.c_double*10)()
Lms, Lgs, Lo = {}, {}, {}
for k in range(1, 134):
    lib.get_p227(k, buf)
    Lms[k] = buf[0]; Lgs[k] = buf[1]
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
    er = sum(yo[2*j]**2+yo[2*j+1]**2 for j in range(i0,i1))
    if ei > 1e-18: Lo[k] = inv_bs(10*math.log10(er/ei))

# Run exact disc histogram up to k=106 (with tau=5.0), then invert exact dec(k) for k=107..132!
# Note: adjust W_init slightly or note +0.0022 dB offset at k=101..107!
# Wait: WHY was there +0.0022 dB at k=101..107? Let's check!
hist = [0.0]*701
hist[l2bin(-26.0)] = 1.0 / dt4k
LI = -26.0
for k in range(4, 107):
    Lm = Lms[k]; Lg = Lgs[k]
    bm = l2bin(Lm); bmin = l2bin(Lg - 20.0)
    # Use tau=5.0 during steady -24 (Wait: at k=4..100, what was our tau?)
    bI = l2bin(LI)
    Wtot = sum(hist); Wle = sum(hist[:bI+1])
    cdf = Wle / Wtot
    R = cdf / (1.0 - cdf) if cdf < 0.9999 else 999.0
    tau = 2.0 if R >= 3.18 else (5.0 if R <= 1.27 else 5.0 - 3.0*(R-1.27)/(3.18-1.27))
    dec = math.exp(-dt4k / tau)
    for j in range(701):
        if hist[j] > 0.0: hist[j] *= dec
    hist[bm] += 1.0
    wg = sum(hist[bmin:]); pg = sum(hist[j]*bin_p[j] for j in range(bmin, 701))
    LI = 10.0*math.log10(pg/wg) - 0.691
print(f"  At k=106: Lo={Lo[106]:.5f}, LI={LI:.5f}, diff={LI-Lo[106]:+.5f}")
# Shift Lo by +0.0022? No, print raw dec_ex solving d(P_I) match!
print("  k  |   Lo      |  Lm    | cdf_le  cdf_lt  Wbi/Wt |  Wtot  |  dec_ex   tau_ex (matching dLo)")
for k in range(107, 132):
    Lm = Lms[k]; Lg = Lgs[k]
    bm = l2bin(Lm); bmin = l2bin(Lg - 20.0); bI = l2bin(LI)
    Wtot = sum(hist); Wle = sum(hist[:bI+1]); Wlt = sum(hist[:bI]); Wbi = hist[bI]
    cdf_le = Wle / Wtot; cdf_lt = Wlt / Wtot
    # Match EXACT step change dLo = Lo[k] - Lo[k-1]!
    L_tgt = LI + (Lo[k] - Lo[k-1])
    P_tgt = 10.0**((L_tgt + 0.691)/10.0)
    W_old = sum(hist[bmin:]); P_old = sum(hist[j]*bin_p[j] for j in range(bmin, 701))
    dec = (P_tgt - bin_p[bm]) / (P_old - P_tgt * W_old)
    tau = -dt4k / math.log(dec) if 0.5 < dec < 0.99999 else -1.0
    for j in range(701):
        if hist[j] > 0.0: hist[j] *= dec
    hist[bm] += 1.0
    wg = sum(hist[bmin:]); pg = sum(hist[j]*bin_p[j] for j in range(bmin, 701))
    LI = 10.0*math.log10(pg/wg) - 0.691
    print(f" {k:3d} | {Lo[k]:8.5f} | {Lm:6.2f} | {cdf_le:6.4f}  {cdf_lt:6.4f}  {Wbi/Wtot:6.4f} | {Wtot:6.2f} | {dec:8.6f} {tau:7.4f}")

print("\n=== 2. TRUE BRANCH 3 BIN EDGE PROBE (pure B3 at k=100, -14(30)->L_in(70), p28=-14) ===")
# Use L_in around -26.00 dBFS so B2 is -25.3 (BELOW B3 which is around -22.5!)
a14 = 10.0**(-14.0/20.0)
for step in range(-6, 7):
    L_in = -26.00 + 0.02 * step
    a2 = 10.0**(L_in/20.0)
    xb = array.array("f", [0.0]*(2*100*4096))
    for i in range(100*4096):
        s = math.sin(2.0*math.pi*1000.0*i/SR)*(a14 if i < 30*4096 else a2)
        xb[2*i] = xb[2*i+1] = s
    yb = oracle.run_box("Norm", xb, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    b = 95*8; i0, i1 = b*512+256, b*512+512
    ei = sum(xb[2*(j-144)]**2+xb[2*(j-144)+1]**2 for j in range(i0,i1))
    er = sum(yb[2*j]**2+yb[2*j+1]**2 for j in range(i0,i1))
    print(f"  L_in={L_in:7.2f} (L_m≈{L_in-0.021:7.3f}) -> Lo(k=95) = {inv_bs(10*math.log10(er/ei)):9.5f}")
