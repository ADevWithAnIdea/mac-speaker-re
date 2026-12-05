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
def run_m(x, bs=512, p28=-18.0):
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, bs)
    lib.norm_destroy(st)
    return out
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

print("=== 1. SIDE-BY-SIDE B3 STEP-DOWN (p28=-18) k=120..236 ===")
k_on = 120; k_off = 120
a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0)
x = array.array("f", [0.0]*(2*(k_on+k_off)*4096))
for i in range((k_on+k_off)*4096):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*(a14 if i < k_on*4096 else a34)
    x[2*i] = s; x[2*i+1] = s
yo = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
lib.set_p227(1, 0)
yp = run_m(x, 512, -18.0)
buf = (ctypes.c_double*10)()
print("  k   |   Lo      Lp    (err)  |  Lm     Lg   | cdf_le  cdf_g  Wtot   tau")
for k in range(120, 238, 4):
    lib.get_p227(k, buf)
    Lm, Lg, cle, clt, cgt, wbi, Wt, tau, LI, d3 = list(buf)
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
    Lo = inv_bs(10*math.log10(sum(yo[2*j]**2+yo[2*j+1]**2 for j in range(i0,i1))/ei))
    Lp = inv_bs(10*math.log10(sum(yp[2*j]**2+yp[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f" {k:3d}  | {Lo:7.3f} {Lp:7.3f}({Lp-Lo:+.4f}) | {Lm:6.2f} {Lg:6.2f} | {cle:6.4f} {cgt:6.4f} {Wt:5.2f} {tau:5.3f}")

print("\n=== 2. SIDE-BY-SIDE 3-LEVEL (-14 -> -20 -> -30, p28=-14) ===")
k1, k2, k3 = 96, 48, 96
a20 = 10.0**(-20.0/20.0); a30 = 10.0**(-30.0/20.0)
x3 = array.array("f", [0.0]*(2*(k1+k2+k3)*4096))
for i in range((k1+k2+k3)*4096):
    k = i // 4096
    amp = a14 if k < k1 else (a20 if k < k1+k2 else a30)
    s = math.sin(2.0*math.pi*1000.0*i/SR)*amp
    x3[2*i] = s; x3[2*i+1] = s
y3o = oracle.run_box("Norm", x3, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
lib.set_p227(1, 0)
y3p = run_m(x3, 512, -14.0)
print("  3-level SNR (tmode=1):", oracle.compare_f32(y3o, y3p)["snr_db"])
for k in [105,115,125,135,143,155,165,175,185,195,205,215,225,235]:
    lib.get_p227(k, buf)
    Lm, Lg, cle, clt, cgt, wbi, Wt, tau, LI, d3 = list(buf)
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x3[2*(j-144)]**2+x3[2*(j-144)+1]**2 for j in range(i0,i1))
    Lo = inv_bs(10*math.log10(sum(y3o[2*j]**2+y3o[2*j+1]**2 for j in range(i0,i1))/ei))
    Lp = inv_bs(10*math.log10(sum(y3p[2*j]**2+y3p[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f" {k:3d}  | {Lo:7.3f} {Lp:7.3f}({Lp-Lo:+.4f}) | {Lm:6.2f} {Lg:6.2f} | {cle:6.4f} {cgt:6.4f} {Wt:5.2f} {tau:5.3f}")
