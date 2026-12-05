import array, ctypes, math, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
lib = ctypes.CDLL(str(SCRATCH / "libp210_test.dylib"))
lib.norm_create.argtypes = [
    ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int
]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p210.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int]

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

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
data = {c: (oracle.read_f32(oracle.CAPTURES_DIR/f"{c}_v100_Poff/00_in.f32"),
            oracle.read_f32(oracle.CAPTURES_DIR/f"{c}_v100_Poff/01_Norm.f32")) for c in clips}

def run_cfg(label, ung=1, bioff=0, r0=1.25, r1=3.25, tshape=0, sn=64, smode=0):
    lib.set_p210(ung, bioff, r0, r1, tshape, sn, smode)
    snrs = []; parts = []
    for clip in clips:
        xin, ref = data[clip]
        nf = len(xin)//2; out = array.array("f", [0.0])*(2*nf)
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
        lib.norm_process_interleaved(st, (ctypes.c_float*len(xin)).from_buffer(xin), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
        lib.norm_destroy(st)
        s = oracle.compare_f32(ref, out)["snr_db"]; snrs.append(s); parts.append(f"{clip[:4]}={s:5.2f}")
    print(f"{label:32s}: mean={sum(snrs)/5:6.2f} | " + " ".join(parts))

print("=== 1. COMBINE ung=1 WITH R=[1.25,3.25] AND RING SHIFT ===")
run_cfg("ung=1 R=[1.25,3.25] sn=0", ung=1, r0=1.25, r1=3.25, tshape=0, sn=0, smode=0)
run_cfg("ung=1 R=[1.25,3.25] sn=64 sm=0", ung=1, r0=1.25, r1=3.25, tshape=0, sn=64, smode=0)
run_cfg("ung=1 R=[1.25,3.25] sn=48 sm=1", ung=1, r0=1.25, r1=3.25, tshape=0, sn=48, smode=1)
run_cfg("ung=1 R=[1.25,3.25] sn=100 sm=0", ung=1, r0=1.25, r1=3.25, tshape=0, sn=100, smode=0)
run_cfg("ung=1 tshape=1 sn=48 sm=1", ung=1, tshape=1, sn=48, smode=1)
run_cfg("ung=1 tshape=1 sn=64 sm=0", ung=1, tshape=1, sn=64, smode=0)
run_cfg("ung=1 R=[1.20,3.30] sn=48 sm=1", ung=1, r0=1.20, r1=3.30, tshape=0, sn=48, smode=1)
run_cfg("ung=1 R=[1.25,3.35] sn=48 sm=1", ung=1, r0=1.25, r1=3.35, tshape=0, sn=48, smode=1)

print("\n=== 2. INSPECT speech k=53..68 FOR sn=0 vs sn=48(sm=1) vs sn=64(sm=0) vs sn=100 ===")
xin, ref = data["speech"]
nf = len(xin)//2
outs = {}
for name, sn, sm in [("sn0", 0, 0), ("sm1_48", 48, 1), ("sm0_64", 64, 0), ("sn100", 100, 0)]:
    lib.set_p210(1, 0, 1.25, 3.25, 0, sn, sm)
    out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(xin)).from_buffer(xin), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
    lib.norm_destroy(st)
    outs[name] = out

print("  k   (b  ) |    Lo    |   sn0   (err)  | sm1_48  (err)  | sm0_64  (err)  |  sn100  (err)")
for k in range(53, 70):
    b = k*8
    i0, i1 = b*512+256, b*512+512
    ei = sum(xin[2*(j-144)]**2 + xin[2*(j-144)+1]**2 for j in range(i0, i1))
    Lo = inv_bs(10*math.log10(max(sum(ref[2*j]**2+ref[2*j+1]**2 for j in range(i0,i1))/ei, 1e-18)))
    cols = []
    for name in ("sn0", "sm1_48", "sm0_64", "sn100"):
        Lp = inv_bs(10*math.log10(max(sum(outs[name][2*j]**2+outs[name][2*j+1]**2 for j in range(i0,i1))/ei, 1e-18)))
        cols.append(f"{Lp:7.3f}({Lp-Lo:+.3f})")
    print(f" {k:3d} ({b:4d}) | {Lo:8.4f} | " + " | ".join(cols))
