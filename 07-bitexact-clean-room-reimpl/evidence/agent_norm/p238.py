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

def invert_case(name, x, p28, k_start, k_end):
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, p28)])
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    lib.set_p227(1, 0)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
    lib.norm_destroy(st)
    buf = (ctypes.c_double*10)()
    Lms, Lgs, Lo = {}, {}, {}
    for k in range(1, min(256, nf//4096)):
        lib.get_p227(k, buf)
        Lms[k] = buf[0]; Lgs[k] = buf[1]
        b = k*8; i0, i1 = b*512+256, b*512+512
        ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
        er = sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))
        if ei > 1e-18: Lo[k] = inv_bs(10*math.log10(max(er/ei, 1e-18)))

    hist = [0.0]*701
    hist[l2bin(p28)] = 1.0 / dt4k
    LI = p28
    print(f"\n=== {name} (p28={p28}) ===")
    print("  k  |   Lo      LI_5s  |  Lm     cdf_le  cdf_gt |  Wtot  |  dec_ex   tau_ex")
    for k in range(4, k_end+1):
        Lm = Lms[k]; Lg = Lgs[k]
        if Lm <= -70.0: continue
        bm = l2bin(Lm); bmin = l2bin(Lg - 20.0); bI = l2bin(LI)
        Wtot = sum(hist); Wle = sum(hist[:bI+1])
        Wg = sum(hist[bmin:]); Wgl = sum(hist[bmin:bI+1]) if bI >= bmin else 0.0
        cdf_le = Wle / Wtot if Wtot > 1e-12 else 0.0
        cdf_gt = Wgl / Wg if Wg > 1e-12 else 0.0

        # Compute LI if tau=5.0
        dec5 = math.exp(-dt4k / 5.0)
        W_old = sum(hist[bmin:])
        P_old = sum(hist[j]*bin_p[j] for j in range(bmin, 701))
        p_bm = bin_p[bm] if bm >= bmin else 0.0
        add_w = 1.0 if bm >= bmin else 0.0
        LI5 = 10.0*math.log10(max((dec5*P_old + p_bm)/(dec5*W_old + add_w), 1e-18)) - 0.691

        dec = dec5
        if k >= k_start:
            P_tgt = 10.0**((Lo[k] + 0.691)/10.0)
            num = P_tgt * add_w - p_bm
            den = P_old - P_tgt * W_old
            if abs(den) > 1e-18:
                dec_try = num / den
                if 0.80 < dec_try < 1.05:
                    dec = dec_try
        for j in range(701):
            if hist[j] > 0.0: hist[j] *= dec
        hist[bm] += 1.0
        wg = sum(hist[bmin:])
        pg = sum(hist[j]*bin_p[j] for j in range(bmin, 701))
        LI = 10.0*math.log10(max(pg/wg, 1e-18)) - 0.691
        tau = -dt4k / math.log(dec) if 0.5 < dec < 0.9999 else -1.0
        if k >= k_start - 3:
            print(f" {k:3d} | {Lo[k]:7.4f} {LI5:7.4f} | {Lm:6.2f}  {cdf_le:6.4f}  {cdf_gt:6.4f} | {Wtot:6.2f} | {dec:8.6f} {tau:7.4f}")

# 1. Startup -14 dBFS with p28 = -18
a14 = 10.0**(-14.0/20.0)
x = array.array("f", [0.0]*(2*40*4096))
for i in range(40*4096):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*a14
    x[2*i] = x[2*i+1] = s
invert_case("Startup -14 (p28=-18)", x, -18.0, 11, 27)
invert_case("Startup -14 (p28=-24)", x, -24.0, 14, 27)
