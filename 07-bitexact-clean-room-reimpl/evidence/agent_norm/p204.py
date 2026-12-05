import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
so_path = SCRATCH / "libp203_pfbox.dylib"
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [
    ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int
]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_cfg.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]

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

def run_m(x, d=25, l=74, pf=2, p28=-18.0):
    lib.set_cfg(d, l, pf)
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
    lib.norm_destroy(st)
    return out

print("=== 1. COMPARE p201 1-BLOCK PULSE (0 dBFS @ b_p=320, 326): ORACLE vs pf=2 d=25 L=74 ===")
a10 = 10.0**(-10.0/20.0); a50 = 10.0**(-50.0/20.0)
for b_p in (320, 326):
    nb = 480
    x = array.array("f", [0.0]*(2*nb*512))
    for b in range(nb):
        amp = a10 if b < 160 else (1.0 if b == b_p else a50)
        for j in range(512):
            i = b*512 + j; s = amp * math.sin(2.0*math.pi*1000.0*i/SR)
            x[2*i] = s; x[2*i+1] = s
    yo = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -10.0)])
    yp = run_m(x, d=25, l=74, pf=2, p28=-10.0)
    print(f"--- b_p={b_p} ---")
    po, pp = None, None
    for k in range(42, 57):
        b = k*8; i0, i1 = b*512+256, b*512+512
        ei = sum(x[2*(j-144)]**2 + x[2*(j-144)+1]**2 for j in range(i0, i1))
        er = sum(yo[2*j]**2 + yo[2*j+1]**2 for j in range(i0, i1))
        ep = sum(yp[2*j]**2 + yp[2*j+1]**2 for j in range(i0, i1))
        Lo = inv_bs(10*math.log10(max(er/ei, 1e-18)))
        Lp = inv_bs(10*math.log10(max(ep/ei, 1e-18)))
        dLo = 0.0 if po is None else Lo - po
        dLp = 0.0 if pp is None else Lp - pp
        po, pp = Lo, Lp
        print(f"  k={k:2d} lag={b-b_p:3d}: dLo={dLo:+8.5f}  dLp={dLp:+8.5f}  (diff={dLp-dLo:+8.5f}) | Lo={Lo:8.4f} Lp={Lp:8.4f}")

print("\n=== 2. COMPARE B3 STEP-DOWN STARTUP k=1..25 (pf=2 d=25 L=74 vs d=26 L=72) ===")
n_seg = 120 * 4096
a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0)
x_b3 = array.array("f", [0.0]*(2*2*n_seg))
for i in range(2*n_seg):
    s = math.sin(2*math.pi*1000.0*i/SR)*(a14 if i < n_seg else a34)
    x_b3[2*i] = s; x_b3[2*i+1] = s
yo = oracle.run_box("Norm", x_b3, 2, block_size=512)
yp1 = run_m(x_b3, d=25, l=74, pf=2)
yp2 = run_m(x_b3, d=26, l=72, pf=2)
for k in [8, 9, 10, 11, 12, 14, 16, 20, 30, 60, 120, 140, 150, 170, 200, 235]:
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x_b3[2*(j-144)]**2 + x_b3[2*(j-144)+1]**2 for j in range(i0, i1))
    Lo  = inv_bs(10*math.log10(sum(yo[2*j]**2+yo[2*j+1]**2 for j in range(i0,i1))/ei))
    Lp1 = inv_bs(10*math.log10(sum(yp1[2*j]**2+yp1[2*j+1]**2 for j in range(i0,i1))/ei))
    Lp2 = inv_bs(10*math.log10(sum(yp2[2*j]**2+yp2[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f"  k={k:3d}: Lo={Lo:8.4f} | d25L74={Lp1:8.4f}({Lp1-Lo:+.4f}) | d26L72={Lp2:8.4f}({Lp2-Lo:+.4f})")

print("\n=== 3. NEW TOP ERROR HOTSPOTS ON ALL 5 REAL TRACKS (pf=2 d=25 L=74) ===")
clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
for clip in clips:
    d = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(d/"00_in.f32"); ref = oracle.read_f32(d/"01_Norm.f32")
    pred = run_m(xin, d=25, l=74, pf=2)
    nf = len(xin)//2; nb = nf//512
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
