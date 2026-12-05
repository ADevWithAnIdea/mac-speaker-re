import array, ctypes, math, subprocess, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
src = open(f"{SCR}/p157_b3.c").read()

# Add a trace callback/array output per 512-block to inspect internal state on system_sounds!
src_tr = src.replace(
    "int cdf_mode, int pg_freeze\n)",
    "int cdf_mode, int pg_freeze, double *tr\n)"
).replace(
    "        float u = (float)pow(10.0, eval_bspline_curve(L_eff) / 20.0);",
    """        if (tr) {
            size_t b = pos / 512;
            tr[b*8 + 0] = L_det1;
            tr[b*8 + 1] = L_det2;
            tr[b*8 + 2] = L_det3;
            tr[b*8 + 3] = L_I;
            tr[b*8 + 4] = 10.0*log10(p_gate > 1e-18 ? p_gate : 1e-18) - 0.691;
            tr[b*8 + 5] = det1_tau;
            tr[b*8 + 6] = (double)sil_cnt;
            tr[b*8 + 7] = (double)was_sil;
        }
        float u = (float)pow(10.0, eval_bspline_curve(L_eff) / 20.0);"""
)
open(f"{SCR}/p158_tr.c", "w").write(src_tr)
subprocess.check_call([
    "clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm",
    f"{SCR}/p158_tr.c", "-o", f"{SCR}/p158_tr.dylib"
])
lib = ctypes.CDLL(f"{SCR}/p158_tr.dylib")
lib.run_sim.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p
]

def eval_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(z):
        if z <= T - (M + U): return M
        if z <= T: return (-M / (M + U)) * (z - T)
        return (-(abs(T) - D) / abs(T)) * (z - T)
    u = (L - T) / 5.5; k = int(math.floor(u)); t = u - k
    w0 = ((1.0 - t)**3)/6.0; w1 = (3*t**3 - 6*t**2 + 4)/6.0
    w2 = (-3*t**3 + 3*t**2 + 3*t + 1)/6.0; w3 = (t**3)/6.0
    return w0*pwl(T+5.5*(k-1)) + w1*pwl(T+5.5*k) + w2*pwl(T+5.5*(k+1)) + w3*pwl(T+5.5*(k+2))
def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(58):
        mid = 0.5*(lo+hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)
def block_L(x, y, b):
    s0 = b * 512 + 256; s1 = (b + 1) * 512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-6]
    if len(gs) < 8: return None
    gs.sort()
    g = gs[len(gs)//2]
    return inv_curve(20.0 * math.log10(g)) if g > 0 else None

x = array.array("f"); x.frombytes((oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "00_in.f32").read_bytes())
ref = array.array("f"); ref.frombytes((oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32").read_bytes())
nblk = (len(x)//2) // 512 + 1
y = array.array("f", [0.0]*len(x))
tr = array.array("d", [0.0]*(nblk*8))
lib.run_sim(x.buffer_info()[0], y.buffer_info()[0], len(x)//2, 512,
            -18.0, 26, 75, 4, 5, 11.72, 1.30, 3.40, 5.0, 2.0, 20.0, 1, 0, 3, 0, 1, 1, 0, tr.buffer_info()[0])

print("=== system_sounds TRACE: b=136..296 (every 4 blks, plus every blk around 168..184 and 278..292) ===")
print("   b    k   |  L_in   L_ora    L_sim   err   |  L_d1    L_d2    L_d3     L_I    L_gate")
blks = sorted(set(list(range(136, 168, 4)) + list(range(168, 188)) + list(range(188, 276, 8)) + list(range(276, 296)) + list(range(300, 480, 16))))
for b in blks:
    Lo = block_L(x, ref, b); Ls = block_L(x, y, b)
    s0 = b*512; p512 = sum(x[2*i]**2 + x[2*i+1]**2 for i in range(s0, s0+512))/512.0
    Lb = 10.0*math.log10(max(p512, 1e-18))
    d1, d2, d3, li, lg = tr[b*8:b*8+5]
    lo_s = f"{Lo:7.3f}" if Lo is not None else "   None"
    ls_s = f"{Ls:7.3f}" if Ls is not None else "   None"
    er_s = f"{Ls-Lo:+6.3f}" if (Lo is not None and Ls is not None) else "  None"
    print(f" {b:4d} {b/8:5.2f} | {Lb:6.1f} {lo_s} {ls_s} {er_s} | {d1:7.3f} {d2:7.3f} {d3:7.3f} {li:7.3f} {lg:7.2f}")
