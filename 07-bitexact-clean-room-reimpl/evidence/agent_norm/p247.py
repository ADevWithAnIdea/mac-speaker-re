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

k_sil = 35; k_on = 50; nk = k_sil + k_on
a30 = 10.0**(-30.0/20.0)
x = array.array("f", [0.0]*(2*nk*4096))
for i in range(k_sil*4096, nk*4096):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*a30
    x[2*i] = x[2*i+1] = s
y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])

# Extract exact L_m(k) from libp227_diag
nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
lib.set_p227(1, 0)
st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -14.0, 3.0, 0.0, 0.0, 0)
lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
lib.norm_destroy(st)
buf = (ctypes.c_double*10)()
Lms, Lgs, Lo = {}, {}, {}
for k in range(1, nk):
    lib.get_p227(k, buf)
    Lms[k] = buf[0]; Lgs[k] = buf[1]
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
    er = sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))
    if ei > 1e-18: Lo[k] = inv_bs(10*math.log10(er/ei))

print("=== EXACT W_init SOLVE AT dk=4 (k=39) ===")
Lm4 = Lms[k_sil+4]; bm4 = l2bin(Lm4)
P_hi = bin_p[l2bin(-15.5)]
P_bm4 = bin_p[bm4]
P_obs4 = 10.0**((Lo[k_sil+4] + 0.691)/10.0)
W_dec4 = (P_obs4 - P_bm4) / (P_hi - P_obs4)
print(f"  k=39 (dk=4): Lo={Lo[k_sil+4]:.6f}, Lm4={Lm4:.3f} (bin {bm4}), W_after_first_decay = {W_dec4:.6f}")
print(f"    W_dec4 / exp(-dt/5.0) = {W_dec4 / math.exp(-dt4k/5.0):.6f}")
print(f"    W_dec4 / exp(-dt/2.0) = {W_dec4 / math.exp(-dt4k/2.0):.6f}")
print(f"    1.0 / dt4k            = {1.0/dt4k:.6f}")
print(f"    1.0/dt4k * exp(-dt/5) = {(1.0/dt4k)*math.exp(-dt4k/5.0):.6f}")
print(f"    1.0/dt4k * exp(-dt/2) = {(1.0/dt4k)*math.exp(-dt4k/2.0):.6f}")

# Now solve exact dec(k) step by step from dk=5..49 starting with W_init = W_dec4 / exp(-dt/5) vs W_dec4 / exp(-dt/2)!
print("\n=== EXACT STEP-BY-STEP INVERSION dk=4..48 ===")
hist = [0.0]*701
hist[l2bin(-15.5)] = W_dec4
hist[bm4] += 1.0
LI = Lo[k_sil+4]
print("  dk |   Lo      |  Lm    | cdf_le  cdf_lt   R_le   |  Wtot  |  dec_ex   tau_ex")
for dk in range(5, 49):
    k = k_sil + dk
    Lm = Lms[k]; Lg = Lgs[k]
    bm = l2bin(Lm); bmin = l2bin(Lg - 20.0); bI = l2bin(LI)
    Wtot = sum(hist); Wle = sum(hist[:bI+1]); Wlt = sum(hist[:bI])
    cdf_le = Wle / Wtot; cdf_lt = Wlt / Wtot
    R_le = cdf_le / (1.0 - cdf_le) if cdf_le < 0.9999 else 999.0
    W_old = sum(hist[bmin:])
    P_old = sum(hist[j]*bin_p[j] for j in range(bmin, 701))
    p_bm = bin_p[bm] if bm >= bmin else 0.0
    add_w = 1.0 if bm >= bmin else 0.0
    P_tgt = 10.0**((Lo[k] + 0.691)/10.0)
    dec = (P_tgt * add_w - p_bm) / (P_old - P_tgt * W_old)
    for j in range(701):
        if hist[j] > 0.0: hist[j] *= dec
    hist[bm] += 1.0
    wg = sum(hist[bmin:]); pg = sum(hist[j]*bin_p[j] for j in range(bmin, 701))
    LI = 10.0*math.log10(pg/wg) - 0.691
    tau = -dt4k / math.log(dec) if 0.5 < dec < 0.99999 else -1.0
    print(f" {dk:3d} | {Lo[k]:8.5f} | {Lm:6.2f} | {cdf_le:6.4f}  {cdf_lt:6.4f}  {R_le:6.3f} | {Wtot:6.2f} | {dec:8.6f} {tau:7.4f}")
