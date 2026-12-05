import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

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

print("=== 1. MEASURE EXACT W_init AND k_start ON -30 dBFS (p28=-14.0) ===")
# At -30 dBFS, B1 is -37.9, B2 is -34.3, B3 starts at -14.0 -> PURE B3 FROM k=1!!
a30 = 10.0**(-30.0/20.0)
x = array.array("f", [0.0]*(2*24*4096))
for i in range(24*4096):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*a30
    x[2*i] = x[2*i+1] = s
y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
P14 = 10.0**(-14.0/10.0); P30 = 10.0**(-30.0/10.0)
print("  k  |    Lo      |  W_init_implied (if dec=0.983078)  |  ratio P/P14")
dec5 = math.exp(-dt4k/5.0)
# Track exact implied W_init from first drop!
Lo = {}
for k in range(1, 22):
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
    er = sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))
    Lo[k] = inv_bs(10*math.log10(er/ei))
    # Also check block-by-block around k=1..6!
    r = (10.0**(Lo[k]/10.0) - P30) / (P14 - P30)
    # If n pushes of 1 with dec5 happened: W_eff = r / (1-r) * sum_push
    print(f" {k:3d} | {Lo[k]:9.5f}  | r={r:.6f}")

# Check exact block index b where Lo first drops below -14.0000!
print("\n  Fine block-by-block b=0..56 around first drop:")
for b in range(0, 56):
    i0, i1 = b*512+256, b*512+512
    ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
    er = sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))
    if ei > 1e-18:
        L = inv_bs(10*math.log10(er/ei))
        if b < 4 or abs(L - (-14.0)) > 1e-5:
            print(f"    b={b:2d} (k={b//8}, b%8={b%8}): L={L:9.5f}")
            if b >= 48: break

# Compute exact W_k at k=5..18 using W_k = 1 / (1 - r_k / r_{k-1})!
print("\n  Exact W_tot(k) and dec(k) from k=5..20:")
rs = {k: (10.0**(Lo[k]/10.0) - P30)/(P14 - P30) for k in range(1, 22)}
W = {}
for k in range(4, 21):
    if rs[k] < rs[k-1] - 1e-6:
        W[k] = 1.0 / (1.0 - rs[k]/rs[k-1])
for k in sorted(W):
    dec = (W[k] - 1.0) / W[k-1] if k-1 in W else 0.0
    tau = -dt4k / math.log(dec) if 0.5 < dec < 0.9999 else -1.0
    print(f"    k={k:2d}: Lo={Lo[k]:8.4f} | W_tot={W[k]:8.4f} | dec={dec:.6f} | tau={tau:6.3f}")

# 2. Check quiet-onset -1.500 dB firings on all 5 real tracks!
print("\n=== 2. QUIET-ONSET (-1.500 dB) FIRINGS ON ALL 5 REAL TRACKS ===")
SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()
c_mod = c_src.replace(
    "                st->L_d3_track -= 1.5;",
    "                printf(\"  ONSET FIRE at sample=%zu (k=%d, b=%zu): L_fast=%.2f L_min=%.2f L_d3=%.3f -> %.3f\\n\", st->sample_idx, st->det3_k, st->sample_idx/512, L_fast_db, st->onset_L_min, st->L_d3_track, st->L_d3_track-1.5); fflush(stdout);\n                st->L_d3_track -= 1.5;"
)
c_path = SCRATCH / "p245_onset.c"; so_path = SCRATCH / "libp245_onset.dylib"
c_path.write_text(c_mod)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]

for t in ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]:
    print(f"--- {t} ---")
    xin = oracle.read_f32(oracle.CAPTURES_DIR/f"{t}_v100_Poff/00_in.f32")
    nf = len(xin)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(xin)).from_buffer(xin), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
    lib.norm_destroy(st)
