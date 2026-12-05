import array, ctypes, math, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
lib = ctypes.CDLL(str(SCRATCH / "libp214_test.dylib"))
lib.norm_create.argtypes = [
    ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int
]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p214.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]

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

lib.set_p214(3, 0, 75, 5, 1.25, 3.35)

print("=== 1. TOP ERROR HOTSPOTS FOR pf=5 d64=0 bl=75 (64.20 dB MEAN!) ===")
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

print("\n=== 2. B3 STEP-DOWN -14->-34 dBFS RESIDUALS (pf=5 d64=0 bl=75) ===")
SR = 48000; n_seg = 120 * 4096; a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0)
x_b3 = array.array("f", [0.0]*(2*2*n_seg))
for i in range(2*n_seg):
    s = math.sin(2*math.pi*1000.0*i/SR)*(a14 if i < n_seg else a34)
    x_b3[2*i] = s; x_b3[2*i+1] = s
yo = oracle.run_box("Norm", x_b3, 2, block_size=512)
nf = len(x_b3)//2; yp = array.array("f", [0.0])*(2*nf)
st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
lib.norm_process_interleaved(st, (ctypes.c_float*len(x_b3)).from_buffer(x_b3), (ctypes.c_float*len(yp)).from_buffer(yp), nf, 512)
lib.norm_destroy(st)
for k in [8, 9, 10, 11, 12, 13, 14, 16, 20, 30, 60, 120, 145, 155, 175, 200, 235]:
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x_b3[2*(j-144)]**2+x_b3[2*(j-144)+1]**2 for j in range(i0,i1))
    Lo = inv_bs(10*math.log10(sum(yo[2*j]**2+yo[2*j+1]**2 for j in range(i0,i1))/ei))
    Lp = inv_bs(10*math.log10(sum(yp[2*j]**2+yp[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f"  k={k:3d}: Lo={Lo:8.4f} Lp={Lp:8.4f} (dL={Lp-Lo:+.4f})")

print("\n=== 3. TEST bs=256 WITH pf=5 d64=0 bl=75 vs pf=2 bd=0 bl=75 ===")
for label, pfmode in [("pf=5 d64=0 bl=75", 5), ("pf=2 bd=0 bl=75", 2)]:
    lib.set_p214(3, 0, 75, pfmode, 1.25, 3.35)
    snrs = []; parts = []
    for clip in ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]:
        d = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
        xin = oracle.read_f32(d/"00_in.f32")
        ref = oracle.run_box("Norm", xin, 2, block_size=256)
        nf = len(xin)//2; pred = array.array("f", [0.0])*(2*nf)
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
        lib.norm_process_interleaved(st, (ctypes.c_float*len(xin)).from_buffer(xin), (ctypes.c_float*len(pred)).from_buffer(pred), nf, 256)
        lib.norm_destroy(st)
        s = oracle.compare_f32(ref, pred)["snr_db"]; snrs.append(s); parts.append(f"{clip[:4]}={s:5.2f}")
    print(f"  bs=256 {label:20s}: mean={sum(snrs)/5:6.2f} | " + " ".join(parts))
