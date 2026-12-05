import array, ctypes, math, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
lib = ctypes.CDLL(str(SCRATCH / "libp235_test.dylib"))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p235.argtypes = [ctypes.c_double, ctypes.c_double]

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

print("=== 1. TARGET A: STARTUP k=1..30 ON -14 dBFS (p28=-18.0) ===")
n_seg = 40 * 4096; a14 = 10.0**(-14.0/20.0)
x = array.array("f", [0.0]*(2*n_seg))
for i in range(n_seg):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*a14
    x[2*i] = x[2*i+1] = s
yo = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
lib.set_p235(1.27, 3.18)
yp = run_m(x, 512, -18.0)
print("  k   |    Lo       Lp     (Lp-Lo)")
for k in range(1, 32):
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
    Lo = inv_bs(10*math.log10(sum(yo[2*j]**2+yo[2*j+1]**2 for j in range(i0,i1))/ei))
    Lp = inv_bs(10*math.log10(sum(yp[2*j]**2+yp[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f" {k:3d}  | {Lo:8.4f}  {Lp:8.4f} ({Lp-Lo:+.5f})")

# Also test p28=-24, -14 dBFS (bigger gap, no lock until k=?)!
print("\n=== 1b. STARTUP k=1..30 ON -14 dBFS (p28=-24.0) ===")
yo24 = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -24.0)])
yp24 = run_m(x, 512, -24.0)
for k in range(1, 28):
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
    Lo = inv_bs(10*math.log10(sum(yo24[2*j]**2+yo24[2*j+1]**2 for j in range(i0,i1))/ei))
    Lp = inv_bs(10*math.log10(sum(yp24[2*j]**2+yp24[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f" {k:3d}  | {Lo:8.4f}  {Lp:8.4f} ({Lp-Lo:+.5f})")

print("\n=== 2. TARGET B: music_synth k=60..108 (OLD vs NEW) ===")
d = oracle.CAPTURES_DIR / "music_synth_v100_Poff"
xin = oracle.read_f32(d/"00_in.f32"); ref = oracle.read_f32(d/"01_Norm.f32")
lib.set_p235(1.25, 3.35); p_old = run_m(xin, 512)
lib.set_p235(1.27, 3.18); p_new = run_m(xin, 512)
print("  k   |    Lo     L_old(err)      L_new(err)")
for k in range(60, 108, 2):
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(xin[2*(j-144)]**2+xin[2*(j-144)+1]**2 for j in range(i0,i1))
    if ei < 1e-12: continue
    Lo = inv_bs(10*math.log10(sum(ref[2*j]**2+ref[2*j+1]**2 for j in range(i0,i1))/ei))
    L1 = inv_bs(10*math.log10(sum(p_old[2*j]**2+p_old[2*j+1]**2 for j in range(i0,i1))/ei))
    L2 = inv_bs(10*math.log10(sum(p_new[2*j]**2+p_new[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f" {k:3d}  | {Lo:7.3f}  {L1:7.3f}({L1-Lo:+.3f})  {L2:7.3f}({L2-Lo:+.3f})")

print("\n=== 3. TARGET C: system_sounds k=78..136 ===")
d = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
xin = oracle.read_f32(d/"00_in.f32"); ref = oracle.read_f32(d/"01_Norm.f32")
lib.set_p235(1.27, 3.18); p_new = run_m(xin, 512)
for k in [80,81,82,83,84,99,100,101,102,103,118,119,120,121,122,129,130,131,132,133]:
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(xin[2*(j-144)]**2+xin[2*(j-144)+1]**2 for j in range(i0,i1))
    if ei < 1e-12: print(f" {k:3d}  | SILENT"); continue
    Lo = inv_bs(10*math.log10(sum(ref[2*j]**2+ref[2*j+1]**2 for j in range(i0,i1))/ei))
    L2 = inv_bs(10*math.log10(sum(p_new[2*j]**2+p_new[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f" {k:3d}  | {Lo:7.3f}  {L2:7.3f}({L2-Lo:+.4f})")
