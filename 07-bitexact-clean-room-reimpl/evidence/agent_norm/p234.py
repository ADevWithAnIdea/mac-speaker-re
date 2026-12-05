import array, ctypes, math, subprocess, sys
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

def get_case(name, x, p28):
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, p28)])
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    lib.set_p227(1, 0)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
    lib.norm_destroy(st)
    buf = (ctypes.c_double*10)()
    Lms, Lgs, Lo = {}, {}, {}
    nk = nf // 4096
    for k in range(1, min(256, nk)):
        lib.get_p227(k, buf)
        Lms[k] = buf[0]; Lgs[k] = buf[1]
        b = k*8; i0, i1 = b*512+256, b*512+512
        ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
        er = sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))
        if ei > 1e-18: Lo[k] = inv_bs(10*math.log10(max(er/ei, 1e-18)))
    return name, p28, nk, Lms, Lgs, Lo

a14 = 10.0**(-14.0/20.0); a20 = 10.0**(-20.0/20.0); a30 = 10.0**(-30.0/20.0); a34 = 10.0**(-34.0/20.0)
a28 = 10.0**(-28.0/20.0); a22 = 10.0**(-22.0/20.0)

x1 = array.array("f", [0.0]*(2*240*4096))
for i in range(240*4096):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*(a14 if i < 120*4096 else a34)
    x1[2*i] = s; x1[2*i+1] = s
c1 = get_case("2lvl(-14)", x1, -14.0)
c1b = get_case("2lvl(-18)", x1, -18.0)

x3 = array.array("f", [0.0]*(2*240*4096))
for i in range(240*4096):
    k = i // 4096; amp = a14 if k < 96 else (a20 if k < 144 else a30)
    s = math.sin(2.0*math.pi*1000.0*i/SR)*amp
    x3[2*i] = s; x3[2*i+1] = s
c3 = get_case("3lvl(-30)", x3, -14.0)

x4 = array.array("f", [0.0]*(2*240*4096))
for i in range(240*4096):
    k = i // 4096; amp = a14 if k < 60 else (a20 if k < 140 else a34)
    s = math.sin(2.0*math.pi*1000.0*i/SR)*amp
    x4[2*i] = s; x4[2*i+1] = s
c4 = get_case("3lvl(-34)", x4, -14.0)

xu = array.array("f", [0.0]*(2*240*4096))
for i in range(240*4096):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*(a28 if i < 120*4096 else a22)
    xu[2*i] = s; xu[2*i+1] = s
cu = get_case("stepup", xu, -28.0)

def sim_R(case, R0, R1, k_eval_start, k_eval_end, post_push=False, verbose=False):
    name, p28, nk, Lms, Lgs, Lo = case
    hist = [0.0]*701
    hist[l2bin(p28)] = 1.0 / dt4k
    LI = p28
    errs = []
    for k in range(4, k_eval_end+1):
        Lm = Lms[k]; Lg = Lgs[k]
        if Lm <= -70.0: continue
        bm = l2bin(Lm); bmin = l2bin(Lg - 20.0); bI = l2bin(LI)
        if not post_push:
            Wtot = sum(hist); Wle = sum(hist[:bI+1])
            cdf = Wle / Wtot if Wtot > 1e-12 else 0.0
            if cdf >= 0.9999: tau = 2.0
            else:
                R = cdf / (1.0 - cdf)
                tau = 2.0 if R >= R1 else (5.0 if R <= R0 else 5.0 - 3.0*(R - R0)/(R1 - R0))
            dec = math.exp(-dt4k / tau)
            for j in range(701):
                if hist[j] > 0.0: hist[j] *= dec
            hist[bm] += 1.0
        else:
            hist[bm] += 1.0
            Wtot = sum(hist); Wle = sum(hist[:bI+1])
            cdf = Wle / Wtot if Wtot > 1e-12 else 0.0
            if cdf >= 0.9999: tau = 2.0
            else:
                R = cdf / (1.0 - cdf)
                tau = 2.0 if R >= R1 else (5.0 if R <= R0 else 5.0 - 3.0*(R - R0)/(R1 - R0))
            dec = math.exp(-dt4k / tau)
            for j in range(701):
                if hist[j] > 0.0: hist[j] *= dec
        wg = sum(hist[bmin:])
        pg = sum(hist[j]*bin_p[j] for j in range(bmin, 701))
        LI = 10.0*math.log10(max(pg/wg, 1e-18)) - 0.691
        if k >= k_eval_start:
            errs.append((k, LI, Lo[k], LI - Lo[k], cdf, tau))
    if verbose:
        for k, li, lo, e, cdf, tau in errs:
            if k % 4 == 0:
                print(f"    k={k:3d}: Lo={lo:7.4f} LI={li:7.4f} ({e:+.5f}) | cdf={cdf:.4f} tau={tau:.3f}")
    return max(abs(x[3]) for x in errs), math.sqrt(sum(x[3]**2 for x in errs)/len(errs))

print("=== 1. FINE 2D SEARCH ON R[R0, R1] (pre-push vs post-push) ===")
for post in (False, True):
    best = (1e9, 0, 0, None)
    for i0 in range(115, 145):
        R0 = i0 * 0.01
        for i1 in range(300, 330):
            R1 = i1 * 0.01
            e1 = sim_R(c1, R0, R1, 145, 236, post)[0]
            e1b = sim_R(c1b, R0, R1, 145, 236, post)[0]
            e3 = sim_R(c3, R0, R1, 150, 235, post)[0]
            e4 = sim_R(c4, R0, R1, 155, 225, post)[0]
            mx = max(e1, e1b, e3, e4)
            if mx < best[0]:
                best = (mx, R0, R1, (e1, e1b, e3, e4))
    print(f"  post_push={post}: best max={best[0]:.6f} dB at R0={best[1]:.2f}, R1={best[2]:.2f} | per-case={[round(v,6) for v in best[3]]}")

print("\n=== 2. INSPECT RESIDUALS AT BEST R[R0, R1] ===")
print("  --- 3lvl(-30) ---")
sim_R(c3, 1.32, 3.16, 150, 235, False, verbose=True)
print("  --- stepup(-28 -> -22) ---")
sim_R(cu, 1.32, 3.16, 120, 176, False, verbose=True)
