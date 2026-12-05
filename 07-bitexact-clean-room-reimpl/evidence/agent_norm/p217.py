import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
SR = 48000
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

print("=== 1. DIAGNOSE WHY EXACT p209 tau(cdf) (tmode=2) LOST -9.7 dB ON music_synth ===")
lib = ctypes.CDLL(str(SCRATCH / "libp216_test.dylib"))
lib.norm_create.argtypes = [
    ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int
]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p216.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int]

d = oracle.CAPTURES_DIR / "music_synth_v100_Poff"
xin = oracle.read_f32(d/"00_in.f32"); ref = oracle.read_f32(d/"01_Norm.f32")
nf = len(xin)//2; nb = nf//512
outs = {}
for name, tm in [("R125_335", 0), ("p209_tbl", 2)]:
    lib.set_p216(0, 0, tm, 11.71875, 1.25, 3.35, 600, 0)
    out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(xin)).from_buffer(xin), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
    lib.norm_destroy(st)
    outs[name] = out
print("  k   (b  ) |    Lo    | R125_335 (err)  | p209_tbl (err)")
for k in range(10, nb//8, 4):
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(xin[2*(j-144)]**2+xin[2*(j-144)+1]**2 for j in range(i0,i1))
    if ei < 1e-12: continue
    Lo = inv_bs(10*math.log10(sum(ref[2*j]**2+ref[2*j+1]**2 for j in range(i0,i1))/ei))
    L0 = inv_bs(10*math.log10(sum(outs["R125_335"][2*j]**2+outs["R125_335"][2*j+1]**2 for j in range(i0,i1))/ei))
    L2 = inv_bs(10*math.log10(sum(outs["p209_tbl"][2*j]**2+outs["p209_tbl"][2*j+1]**2 for j in range(i0,i1))/ei))
    if abs(L2 - Lo) > 0.04 or abs(L0 - Lo) > 0.04:
        print(f" {k:3d} ({b:4d}) | {Lo:8.4f} | {L0:8.4f}({L0-Lo:+.4f}) | {L2:8.4f}({L2-Lo:+.4f})")

print("\n=== 2. BRANCH 2 ISOLATED RELEASE (-12 dBFS 1.5s -> -36 dBFS 3.0s) ===")
# Note: use p28 = -36 so B3 stays low? Wait: during -12 dBFS for 1.5s, B3 rises to ~-22 while B2 rises to -16.3!
# So when -12 drops to -36 at b=140, B2 drops from -16.3 down to -22 cleanly (ZERO B1/B3 interference)!
n1 = 140 * 512; n2 = 240 * 512
a12 = 10.0**(-12.0/20.0); a36 = 10.0**(-36.0/20.0)
x_b2r = array.array("f", [0.0]*(2*(n1+n2)))
for i in range(n1+n2):
    s = math.sin(2.0*math.pi*1000.0*i/SR) * (a12 if i < n1 else a36)
    x_b2r[2*i] = s; x_b2r[2*i+1] = s
yo = oracle.run_box("Norm", x_b2r, 2, block_size=512, overrides=[("Norm", 28, -36.0)])
lib.set_p216(0, 0, 0, 11.71875, 1.25, 3.35, 600, 0)
yp = array.array("f", [0.0])*(2*(n1+n2))
st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -36.0, 3.0, 0.0, 0.0, 0)
lib.norm_process_interleaved(st, (ctypes.c_float*len(x_b2r)).from_buffer(x_b2r), (ctypes.c_float*len(yp)).from_buffer(yp), n1+n2, 512)
lib.norm_destroy(st)
# Check B2 release window b=185..245 (where B2 flips at b=188 and releases from -16.33 down to -21)
for b in range(185, 245, 5):
    i0, i1 = b*512+256, b*512+512
    ei = sum(x_b2r[2*(j-144)]**2+x_b2r[2*(j-144)+1]**2 for j in range(i0,i1))
    Lo = inv_bs(10*math.log10(sum(yo[2*j]**2+yo[2*j+1]**2 for j in range(i0,i1))/ei))
    Lp = inv_bs(10*math.log10(sum(yp[2*j]**2+yp[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f"  b={b:3d}: Lo={Lo:9.5f} Lp={Lp:9.5f} (diff={Lp-Lo:+.6f})")
# Compute exact tau_b2 from b=195..235 where L_m0 = -35.3344
L_m0 = -36.0 + 0.66564
b_a, b_b = 195, 235
def getL(y, b):
    i0, i1 = b*512+256, b*512+512
    ei = sum(x_b2r[2*(j-144)]**2+x_b2r[2*(j-144)+1]**2 for j in range(i0,i1))
    return inv_bs(10*math.log10(sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))/ei))
La, Lb = getL(yo, b_a), getL(yo, b_b)
tau_b2_exact = -((b_b - b_a)*512.0/SR) / math.log((Lb - L_m0)/(La - L_m0))
print(f"  Exact measured tau_b2 (b={b_a}->{b_b}): {tau_b2_exact:.7f} s (ln(10)={math.log(10):.7f}, 2.3157={2.3157})")
print("  B2 release segment (b=185..245) compare:", oracle.fmt_cmp("B2_rel", oracle.compare_f32(yo[2*185*512:2*245*512], yp[2*185*512:2*245*512])))
