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

print("=== 1. TEST STEP-UP D = -4, -6, -10, -16 dB (p28 = L1) ===")
for L1, L2 in [(-28.0, -24.0), (-28.0, -22.0), (-32.0, -22.0), (-38.0, -22.0)]:
    a1 = 10.0**(L1/20.0); a2 = 10.0**(L2/20.0)
    x = array.array("f", [0.0]*(2*200*4096))
    for i in range(200*4096):
        s = math.sin(2.0*math.pi*1000.0*i/SR)*(a1 if i < 100*4096 else a2)
        x[2*i] = x[2*i+1] = s
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, L1)])
    # Extract Lo and compute exact Wtot & tau via 2-level power inversion
    P1 = 10.0**(L1/10.0); P2 = 10.0**(L2/10.0)
    Lo = {}
    for k in range(105, 195):
        b = k*8; i0, i1 = b*512+256, b*512+512
        ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
        er = sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))
        Lo[k] = inv_bs(10*math.log10(max(er/ei, 1e-18)))
    f1 = {k: (10.0**(Lo[k]/10.0) - P2)/(P1 - P2) for k in Lo}
    Wtot = {k: 1.0/(1.0 - f1[k]/f1[k-1]) for k in range(106, 195) if 0 < f1[k]/f1[k-1] < 0.999}
    print(f"\n--- Step-UP {L1} -> {L2} (D={L2-L1:+.1f} dB) ---")
    for k in range(114, 155, 3):
        if k in Wtot and k-1 in Wtot:
            dec = (Wtot[k] - 1.0) / Wtot[k-1]
            tau = -dt4k / math.log(dec) if 0.5 < dec < 0.9999 else -1
            print(f"  k={k:3d}: Lo={Lo[k]:7.3f} | f_old={f1[k-1]:.4f} | Wtot={Wtot[k]:6.2f} | tau={tau:6.3f}")

print("\n=== 2. INSPECT speech k=8..32 AND step_transients k=22..54 ===")
lib2 = ctypes.CDLL(str(SCRATCH / "libp239_test.dylib"))
lib2.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib2.norm_create.restype = ctypes.c_void_p
lib2.norm_destroy.argtypes = [ctypes.c_void_p]
lib2.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib2.set_p239.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]

def run2(x, rc, cm, r0, r1):
    lib2.set_p239(rc, cm, r0, r1)
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib2.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
    lib2.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
    lib2.norm_destroy(st)
    return out

for track, kr in [("speech", range(8, 32)), ("step_transients", list(range(22, 32))+list(range(44, 54))), ("stepped_pink", range(96, 112))]:
    xin = oracle.read_f32(oracle.CAPTURES_DIR/f"{track}_v100_Poff/00_in.f32")
    ref = oracle.read_f32(oracle.CAPTURES_DIR/f"{track}_v100_Poff/01_Norm.f32")
    p_pre = run2(xin, 1, 0, 1.27, 3.18)
    p_post = run2(xin, 1, 2, 1.30, 3.30)
    # Also get Lm, cdf from lib1
    nf = len(xin)//2; tmp = array.array("f", [0.0])*(2*nf)
    lib.set_p227(1, 0)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(xin)).from_buffer(xin), (ctypes.c_float*len(tmp)).from_buffer(tmp), nf, 512)
    lib.norm_destroy(st)
    buf = (ctypes.c_double*10)()
    print(f"\n--- {track} ---")
    print("  k  |    Lo     pre(err)        post(err)      |  Lm     cdf    Wtot")
    for k in kr:
        lib.get_p227(k, buf)
        Lm, Lg, cle, clt, cgt, wbi, Wt, tau, LI, d3 = list(buf)
        b = k*8; i0, i1 = b*512+256, b*512+512
        ei = sum(xin[2*(j-144)]**2+xin[2*(j-144)+1]**2 for j in range(i0,i1))
        if ei < 1e-12: continue
        Lo = inv_bs(10*math.log10(sum(ref[2*j]**2+ref[2*j+1]**2 for j in range(i0,i1))/ei))
        L1 = inv_bs(10*math.log10(sum(p_pre[2*j]**2+p_pre[2*j+1]**2 for j in range(i0,i1))/ei))
        L2 = inv_bs(10*math.log10(sum(p_post[2*j]**2+p_post[2*j+1]**2 for j in range(i0,i1))/ei))
        print(f" {k:3d} | {Lo:7.3f}  {L1:7.3f}({L1-Lo:+.4f}) {L2:7.3f}({L2-Lo:+.4f}) | {Lm:6.2f} {cle:6.3f} {Wt:5.1f}")
