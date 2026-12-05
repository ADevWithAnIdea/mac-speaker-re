import array, ctypes, math, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
lib = ctypes.CDLL(str(SCRATCH / "libp251_test.dylib"))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p251.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]

def run_m(x, hm, ts=0, r0=1.25, r1=3.35):
    lib.set_p251(hm, ts, r0, r1)
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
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

for track in ["stepped_pink", "step_transients"]:
    xin = oracle.read_f32(oracle.CAPTURES_DIR/f"{track}_v100_Poff/00_in.f32")
    ref = oracle.read_f32(oracle.CAPTURES_DIR/f"{track}_v100_Poff/01_Norm.f32")
    p0 = run_m(xin, 0, 0, 1.25, 3.35)
    p1 = run_m(xin, 1, 0, 1.25, 3.35)
    nf = len(ref)//2; nk = nf // 4096
    ke = []
    tot_e = 0.0
    for k in range(nk):
        i0, i1 = 2*k*4096, 2*(k+1)*4096
        e = sum((ref[i]-p1[i])**2 for i in range(i0, i1))
        tot_e += e; ke.append((e, k))
    ke.sort(reverse=True)
    print(f"\n=== {track}: top errors for 1:hist_p ===")
    print("  top k:", ", ".join(f"k={k}({e/tot_e*100:.1f}%)" for e, k in ke[:10]))
    top_ks = sorted(set(k for _, k in ke[:12]))
    for k in top_ks:
        b = k*8; i0, i1 = b*512+256, b*512+512
        ei = sum(xin[2*(j-144)]**2+xin[2*(j-144)+1]**2 for j in range(i0,i1))
        if ei < 1e-12: continue
        Lo = inv_bs(10*math.log10(sum(ref[2*j]**2+ref[2*j+1]**2 for j in range(i0,i1))/ei))
        L0 = inv_bs(10*math.log10(sum(p0[2*j]**2+p0[2*j+1]**2 for j in range(i0,i1))/ei))
        L1 = inv_bs(10*math.log10(sum(p1[2*j]**2+p1[2*j+1]**2 for j in range(i0,i1))/ei))
        print(f"    k={k:3d}: Lo={Lo:7.3f} | disc={L0:7.3f}({L0-Lo:+.4f}) | hist_p={L1:7.3f}({L1-Lo:+.4f})")
