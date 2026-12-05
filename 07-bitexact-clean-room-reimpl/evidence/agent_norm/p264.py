import array, ctypes, math, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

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

print("=== 1. CHECK BIN JUMP AT -55 dBFS AND -65 dBFS (distinguish 10.0100 vs 10.0112 vs 10.0143) ===")
# Use L_hi = -18.0 -> L_in around -55 / -65? Wait: relative gate is -20 dB! So use L_hi = -45 -> -55, and -55 -> -65!
# Wait: below -29 dB, static spline is flat 8.0 dB!! So Lo can't be read below -36 dB!
# Instead, use -18.0 (30) -> -30.0 (30) -> L_in (60) NO, use -24.0 (20) -> -42.0 (80) (L_I stays around -28 dB where spline has full slope!)
for Lc, Lh in [(-45.0, -28.0), (-50.0, -32.0)]:
    a1 = 10.0**(Lh/20.0)
    vals = []
    for i_step in range(-18, 19):
        L_in = Lc + 0.004 * i_step
        a2 = 10.0**(L_in/20.0)
        xb = array.array("f", [0.0]*(2*90*4096))
        for i in range(90*4096):
            s = math.sin(2.0*math.pi*1000.0*i/SR)*(a1 if i < 30*4096 else a2)
            xb[2*i] = xb[2*i+1] = s
        yb = oracle.run_box("Norm", xb, 2, block_size=512, overrides=[("Norm", 28, Lh)])
        b = 85*8; i0, i1 = b*512+256, b*512+512
        ei = sum(xb[2*(j-144)]**2+xb[2*(j-144)+1]**2 for j in range(i0,i1))
        er = sum(yb[2*j]**2+yb[2*j+1]**2 for j in range(i0,i1))
        vals.append((L_in, inv_bs(10*math.log10(er/ei))))
    for idx in range(1, len(vals)):
        d = vals[idx][1] - vals[idx-1][1]
        if abs(d) > 0.003:
            jm = 0.5*(vals[idx-1][0]+vals[idx][0])
            print(f"  L_center={Lc:6.1f} (L_hi={Lh:5.1f}): JUMP at L_in={jm:9.4f} (L_m={jm-0.0242:9.4f}) dLo={d:+.5f}")

print("\n=== 2. INSPECT WHY sd (61.3 dB) AND step_transients (63.2 dB) STILL HAVE ERROR ON 10.01+Wlt ===")
SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
lib = ctypes.CDLL(str(SCRATCH / "libp263_test.dylib"))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p263.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]

def run_m(x, sc, rm, r0, r1, p28=-18.0):
    lib.set_p263(sc, rm, 0, r0, r1)
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
    lib.norm_destroy(st)
    return out

# Check B3 step-down (sd) k=10..30 and k=140..235
n_seg = 120 * 4096; a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0)
x_sd = array.array("f", [0.0]*(2*2*n_seg))
for i in range(2*n_seg):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*(a14 if i < n_seg else a34)
    x_sd[2*i] = x_sd[2*i+1] = s
y_sd = oracle.run_box("Norm", x_sd, 2, block_size=512)
p_old = run_m(x_sd, 10.00, 0, 1.25, 3.35)
p_new = run_m(x_sd, 10.01, 2, 1.27, 3.18)
print("\n--- B3 step-down ---")
for k in [10,11,12,13,14,15,16,18,20,24,27,28,29,30,120,160,200,220,235]:
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x_sd[2*(j-144)]**2+x_sd[2*(j-144)+1]**2 for j in range(i0,i1))
    Lo = inv_bs(10*math.log10(sum(y_sd[2*j]**2+y_sd[2*j+1]**2 for j in range(i0,i1))/ei))
    L0 = inv_bs(10*math.log10(sum(p_old[2*j]**2+p_old[2*j+1]**2 for j in range(i0,i1))/ei))
    L1 = inv_bs(10*math.log10(sum(p_new[2*j]**2+p_new[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f"  k={k:3d}: Lo={Lo:8.4f} | old={L0:8.4f}({L0-Lo:+.4f}) | 10.01+Wlt={L1:8.4f}({L1-Lo:+.4f})")

# Check step_transients k=22..32 and 46..53
xin = oracle.read_f32(oracle.CAPTURES_DIR/"step_transients_v100_Poff/00_in.f32")
ref = oracle.read_f32(oracle.CAPTURES_DIR/"step_transients_v100_Poff/01_Norm.f32")
p_old = run_m(xin, 10.00, 0, 1.25, 3.35)
p_wle = run_m(xin, 10.01, 0, 1.27, 3.18)
p_wlt = run_m(xin, 10.01, 2, 1.27, 3.18)
print("\n--- step_transients ---")
for k in [24,25,26,27,28,29,30,47,48,50,52]:
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(xin[2*(j-144)]**2+xin[2*(j-144)+1]**2 for j in range(i0,i1))
    Lo = inv_bs(10*math.log10(sum(ref[2*j]**2+ref[2*j+1]**2 for j in range(i0,i1))/ei))
    L0 = inv_bs(10*math.log10(sum(p_old[2*j]**2+p_old[2*j+1]**2 for j in range(i0,i1))/ei))
    L1 = inv_bs(10*math.log10(sum(p_wle[2*j]**2+p_wle[2*j+1]**2 for j in range(i0,i1))/ei))
    L2 = inv_bs(10*math.log10(sum(p_wlt[2*j]**2+p_wlt[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f"  k={k:3d}: Lo={Lo:8.4f} | old={L0:8.4f}({L0-Lo:+.4f}) | 10.01+Wle={L1:8.4f}({L1-Lo:+.4f}) | 10.01+Wlt={L2:8.4f}({L2-Lo:+.4f})")
