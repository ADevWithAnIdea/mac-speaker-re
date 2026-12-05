import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dt4k = 4096.0 / SR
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

print("=== 1. COMPARE EXACT ALGEBRAIC tau(CDF) ACROSS D = 6, 10, 16 dB ===")
k_on = 180; k_off = 120
a_hi = 10.0**(-14.0/20.0)
for D in (6.0, 10.0, 16.0):
    a_lo = 10.0**((-14.0 - D)/20.0)
    n_tot = (k_on + k_off) * 4096
    x = array.array("f", [0.0]*(2*n_tot))
    for i in range(n_tot):
        s = math.sin(2.0*math.pi*1000.0*i/SR) * (a_hi if i < k_on*4096 else a_lo)
        x[2*i] = s; x[2*i+1] = s
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    # Use quantized 0.1 dB bin values (-14.0 and -14.0 - D)!
    P_hi = 10.0**(-14.0/10.0); P_lo = 10.0**((-14.0 - D)/10.0)
    Ls = {}
    for k in range(k_on + 15, k_on + k_off):
        b = k*8; i0, i1 = b*512+256, b*512+512
        ei = sum(x[2*(j-144)]**2 + x[2*(j-144)+1]**2 for j in range(i0, i1))
        er = sum(y[2*j]**2 + y[2*j+1]**2 for j in range(i0, i1))
        Ls[k] = inv_bs(10*math.log10(max(er/ei, 1e-18)))
    fhi = {k: (10.0**(Ls[k]/10.0) - P_lo)/(P_hi - P_lo) for k in Ls}
    Wtot = {k: 1.0/(1.0 - fhi[k]/fhi[k-1]) for k in range(k_on+16, k_on+k_off) if fhi[k]/fhi[k-1] < 0.999}
    pts = []
    for target_cdf in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        # find k with cdf(k-1) closest to target_cdf
        best_k = min((k for k in range(k_on+18, k_on+k_off) if k in Wtot and k-1 in Wtot),
                     key=lambda k: abs((1.0 - fhi[k-1]) - target_cdf))
        dec = (Wtot[best_k] - 1.0) / Wtot[best_k-1]
        tau = -dt4k / math.log(dec) if 0.8 < dec < 0.9999 else -1.0
        pts.append(f"{target_cdf:.2f}:{tau:.3f}")
    print(f"  D={D:4.1f} dB: " + "  ".join(pts))

print("\n=== 2. NEW TOP ERROR HOTSPOTS ON ALL 5 REAL TRACKS (shift_ring=1, mean=57.37 dB) ===")
SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
lib = ctypes.CDLL(str(SCRATCH / "libp208_test.dylib"))
lib.norm_create.argtypes = [
    ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int
]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p208.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_int]
lib.set_p208(1, 0, 1.25, 3.25, 0, 1.0, 0)

for clip in ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]:
    d = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(d/"00_in.f32"); ref = oracle.read_f32(d/"01_Norm.f32")
    nf = len(xin)//2; nb = nf//512; pred = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(xin)).from_buffer(xin), (ctypes.c_float*len(pred)).from_buffer(pred), nf, 512)
    lib.norm_destroy(st)
    be = []; te = 0.0; ts = 0.0
    for b in range(nb):
        e2 = 0.0; s2 = 0.0; ma = 0.0
        for i in range(b*512, (b+1)*512):
            for ch in (0, 1):
                df = pred[2*i+ch] - ref[2*i+ch]
                e2 += df*df; s2 += ref[2*i+ch]**2
                if abs(df) > ma: ma = abs(df)
        te += e2; ts += s2; be.append((e2, ma, b))
    we = []
    for w0 in range(0, nb, 32):
        w1 = min(nb, w0+32)
        we2 = sum(be[b][0] for b in range(w0, w1))
        wb = max(range(w0, w1), key=lambda b: be[b][0])
        we.append((we2, w0, w1-1, be[wb][1], wb))
    we.sort(reverse=True)
    print(f"--- {clip} (SNR={10*math.log10(ts/max(te,1e-30)):.2f} dB) ---")
    for we2, w0, w1, ma, wb in we[:3]:
        i0, i1 = wb*512+256, wb*512+512
        ei = sum(xin[2*(j-144)]**2+xin[2*(j-144)+1]**2 for j in range(i0,i1)) if wb>=1 else 0.0
        Lo = inv_bs(10*math.log10(max(sum(ref[2*j]**2+ref[2*j+1]**2 for j in range(i0,i1))/ei,1e-18))) if ei>1e-12 else 0
        Lp = inv_bs(10*math.log10(max(sum(pred[2*j]**2+pred[2*j+1]**2 for j in range(i0,i1))/ei,1e-18))) if ei>1e-12 else 0
        print(f"  b=[{w0:4d}..{w1:4d}] ({100*we2/te:4.1f}% E^2, peak@{wb:4d}, max={ma:.2e}): Lo={Lo:7.3f} Lp={Lp:7.3f} (dL={Lp-Lo:+6.3f})")
