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

def dump_track(name, kr):
    xin = oracle.read_f32(oracle.CAPTURES_DIR/f"{name}_v100_Poff/00_in.f32")
    ref = oracle.read_f32(oracle.CAPTURES_DIR/f"{name}_v100_Poff/01_Norm.f32")
    nf = len(xin)//2; tmp = array.array("f", [0.0])*(2*nf)
    lib.set_p227(1, 0)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(xin)).from_buffer(xin), (ctypes.c_float*len(tmp)).from_buffer(tmp), nf, 512)
    lib.norm_destroy(st)
    buf = (ctypes.c_double*10)()
    print(f"\n=== {name} ===")
    print("  k  |   Lo      Lm      Lg    | cdf_le  cdf_gt  Wtot   LI")
    for k in kr:
        lib.get_p227(k, buf)
        Lm, Lg, cle, clt, cgt, wbi, Wt, tau, LI, d3 = list(buf)
        b = k*8; i0, i1 = b*512+256, b*512+512
        ei = sum(xin[2*(j-144)]**2+xin[2*(j-144)+1]**2 for j in range(i0,i1))
        Lo = inv_bs(10*math.log10(sum(ref[2*j]**2+ref[2*j+1]**2 for j in range(i0,i1))/ei)) if ei > 1e-12 else -99.0
        print(f" {k:3d} | {Lo:7.3f} {Lm:7.2f} {Lg:7.2f} | {cle:6.4f}  {cgt:6.4f} {Wt:5.1f} {LI:7.3f}")

dump_track("step_transients", range(1, 30))
dump_track("speech", range(1, 20))
dump_track("stepped_pink", range(84, 105))
