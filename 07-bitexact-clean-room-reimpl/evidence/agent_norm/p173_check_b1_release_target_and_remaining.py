import array, ctypes, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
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
def get_L512(x, y, b):
    s0 = b * 512 + 256; s1 = (b + 1) * 512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-6]
    if not gs: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

def make_segs512(segs):
    tot = sum(n for n, _ in segs)
    N = tot * 512
    x = array.array("f", [0.0]*(2*N))
    pos = 0
    for nb, amp in segs:
        for i in range(pos, pos + nb*512):
            if amp > 0:
                v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
                x[2*i] = v; x[2*i+1] = v
        pos += nb*512
    return x

# Sec 1: Check Branch 1 release target!
# Warm up det1_tau to 0.064s with 500 blks of -20 dB (p28=-24), then 10 blks of 0 dB (L_det1 = -7.334),
# then 40 blks of L2 = -7.0, -7.5, -8.0, -8.5, -9.0, -10.0 dBFS!
a20 = 10.0**(-20.0/20.0); a0 = 1.0
print("=== Sec 1: Branch 1 release target (500 blks -20 -> 10 blks 0 -> 40 blks L2) ===")
for L2 in [-7.0, -7.5, -8.0, -8.5, -9.0, -10.0]:
    a2 = 10.0**(L2/20.0)
    x = make_segs512([(500, a20), (10, a0), (40, a2)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -24.0)])
    b0 = 510
    vals = [get_L512(x, y, b0 + db) for db in [0, 4, 8, 12, 20, 35]]
    print(f"  L2={L2:5.1f} (Lfast={L2+0.666:6.3f}, Lf1={L2-0.334:6.3f}): " + " ".join(f"{v:7.3f}" for v in vals))

# Sec 2: Inspect system_sounds b=860..1070 Oracle vs p170!
SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
lib = ctypes.CDLL(f"{SCR}/p170_onset.dylib")
lib.run_sim.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int
]
xy = array.array("f"); xy.frombytes((oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "00_in.f32").read_bytes())
ry = array.array("f"); ry.frombytes((oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32").read_bytes())
yy = array.array("f", [0.0]*len(xy))
lib.run_sim(xy.buffer_info()[0], yy.buffer_info()[0], len(xy)//2, 512,
            -18.0, 26, 75, 4, 5, 11.72, 1.30, 3.40, 5.0, 2.0, 20.0, 1, 0, 60, 0, 0, 1, 0, 0, 5)
print("\n=== Sec 2: system_sounds b=850..1070 (step 8) ===")
for b in range(848, 1072, 8):
    Lo = get_L512(xy, ry, b); Ls = get_L512(xy, yy, b)
    s0 = b*512; p512 = sum(xy[2*i]**2 + xy[2*i+1]**2 for i in range(s0, s0+512))/512.0
    lo_s = f"{Lo:8.4f}" if Lo is not None else "    None"
    ls_s = f"{Ls:8.4f}" if Ls is not None else "    None"
    er_s = f"{Ls-Lo:+7.4f}" if (Lo is not None and Ls is not None) else "   None"
    print(f"  b={b:4d} (k={b//8:3d}): L_in={10*math.log10(max(p512,1e-18)):6.1f}  L_ora={lo_s}  L_sim={ls_s}  err={er_s}")

# Sec 3: Inspect speech b=420..432 Oracle vs p170!
xs = array.array("f"); xs.frombytes((oracle.CAPTURES_DIR / "speech_v100_Poff" / "00_in.f32").read_bytes())
rs = array.array("f"); rs.frombytes((oracle.CAPTURES_DIR / "speech_v100_Poff" / "01_Norm.f32").read_bytes())
ys = array.array("f", [0.0]*len(xs))
lib.run_sim(xs.buffer_info()[0], ys.buffer_info()[0], len(xs)//2, 512,
            -18.0, 26, 75, 4, 5, 11.72, 1.30, 3.40, 5.0, 2.0, 20.0, 1, 0, 60, 0, 0, 1, 0, 0, 5)
print("\n=== Sec 3: speech b=422..432 ===")
for b in range(422, 433):
    Lo = get_L512(xs, rs, b); Ls = get_L512(xs, ys, b)
    s0 = b*512; p512 = sum(xs[2*i]**2 + xs[2*i+1]**2 for i in range(s0, s0+512))/512.0
    print(f"  b={b:3d}: L_in={10*math.log10(max(p512,1e-18)):6.1f}  L_ora={Lo:8.4f}  L_sim={Ls:8.4f}  err={Ls-Lo:+7.4f}")
