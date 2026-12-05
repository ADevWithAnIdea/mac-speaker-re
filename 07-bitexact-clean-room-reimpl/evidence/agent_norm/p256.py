import array, ctypes, math, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
lib = ctypes.CDLL(str(SCRATCH / "libp253_test.dylib"))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p251.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]

SR = 48000
def run_m(x, hm, r0=1.27, r1=3.18, p28=-18.0):
    lib.set_p251(hm, 0, r0, r1)
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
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

print("=== 1. COMPARE p255 Sec 3 (-24 -> -20, p28=-26) ===")
a24 = 10.0**(-24.0/20.0); a20 = 10.0**(-20.0/20.0)
x = array.array("f", [0.0]*(2*130*4096))
for i in range(130*4096):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*(a24 if i < 100*4096 else a20)
    x[2*i] = x[2*i+1] = s
yo = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -26.0)])
y0 = run_m(x, 0, 1.27, 3.18, -26.0)
y1 = run_m(x, 1, 1.27, 3.18, -26.0)
y2 = run_m(x, 2, 1.27, 3.18, -26.0)
y5 = run_m(x, 5, 1.27, 3.18, -26.0)
print("  k   |    Lo       disc(err)        hist_p(err)      ringbuf(err)     hp_skip(err)")
for k in [101, 102, 103, 104, 105, 106, 107, 108, 110, 112, 114, 116, 120, 125]:
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
    Lo = inv_bs(10*math.log10(sum(yo[2*j]**2+yo[2*j+1]**2 for j in range(i0,i1))/ei))
    L0 = inv_bs(10*math.log10(sum(y0[2*j]**2+y0[2*j+1]**2 for j in range(i0,i1))/ei))
    L1 = inv_bs(10*math.log10(sum(y1[2*j]**2+y1[2*j+1]**2 for j in range(i0,i1))/ei))
    L2 = inv_bs(10*math.log10(sum(y2[2*j]**2+y2[2*j+1]**2 for j in range(i0,i1))/ei))
    L5 = inv_bs(10*math.log10(sum(y5[2*j]**2+y5[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f" {k:3d}  | {Lo:8.4f}  {L0:8.4f}({L0-Lo:+.4f}) {L1:8.4f}({L1-Lo:+.4f}) {L2:8.4f}({L2-Lo:+.4f}) {L5:8.4f}({L5-Lo:+.4f})")

print("\n=== 2. COMPARE p250 Sec 1 (-14(40) -> -20(120), p28=-14) AT k=155 ===")
a14 = 10.0**(-14.0/20.0)
x2 = array.array("f", [0.0]*(2*160*4096))
for i in range(160*4096):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*(a14 if i < 40*4096 else a20)
    x2[2*i] = x2[2*i+1] = s
yo2 = oracle.run_box("Norm", x2, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
for lbl, hm, r0, r1 in [("disc", 0, 1.27, 3.18), ("hist_p", 1, 1.27, 3.18), ("ringbuf", 2, 1.27, 3.18), ("hp_skip", 5, 1.27, 3.18)]:
    yp = run_m(x2, hm, r0, r1, -14.0)
    b = 155*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x2[2*(j-144)]**2+x2[2*(j-144)+1]**2 for j in range(i0,i1))
    Lo = inv_bs(10*math.log10(sum(yo2[2*j]**2+yo2[2*j+1]**2 for j in range(i0,i1))/ei))
    Lp = inv_bs(10*math.log10(sum(yp[2*j]**2+yp[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f"  {lbl:10s}: Lo={Lo:9.5f} Lp={Lp:9.5f} err={Lp-Lo:+.5f} | full SNR={oracle.compare_f32(yo2, yp)['snr_db']:.2f} dB")
