import array, ctypes, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
lib = ctypes.CDLL(f"{SCR}/p174_b3.dylib")
lib.run_sim.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p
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

# 1. Inspect stepped_pink b=120..650 (step 24)
xp = array.array("f"); xp.frombytes((oracle.CAPTURES_DIR / "stepped_pink_v100_Poff" / "00_in.f32").read_bytes())
rp = array.array("f"); rp.frombytes((oracle.CAPTURES_DIR / "stepped_pink_v100_Poff" / "01_Norm.f32").read_bytes())
yp = array.array("f", [0.0]*len(xp))
trp = array.array("d", [0.0]*(((len(xp)//2)//512 + 1)*4))
lib.run_sim(xp.buffer_info()[0], yp.buffer_info()[0], len(xp)//2, 512,
            -18.0, 26, 75, 4, 5, 11.72, 1.30, 3.40, 5.0, 2.0, 20.0, 1, 0, 60, 0, 0, 1, 0, 0, 5, trp.buffer_info()[0])
print("=== 1. stepped_pink b=104..640 (step 24) ===")
for b in range(104, 650, 24):
    Lo = block_L(xp, rp, b); Ls = block_L(xp, yp, b)
    d1, d2, d3, li = trp[b*4:b*4+4]
    print(f"  b={b:4d} (k={b/8:5.1f}): L_ora={Lo:8.4f}  L_sim={Ls:8.4f} ({Ls-Lo:+.4f}) | d1={d1:7.3f} d2={d2:7.3f} d3={d3:7.3f}")

# 2. Inspect system_sounds b=280..980 (step 32)
xy = array.array("f"); xy.frombytes((oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "00_in.f32").read_bytes())
ry = array.array("f"); ry.frombytes((oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32").read_bytes())
yy = array.array("f", [0.0]*len(xy))
try_ = array.array("d", [0.0]*(((len(xy)//2)//512 + 1)*4))
lib.run_sim(xy.buffer_info()[0], yy.buffer_info()[0], len(xy)//2, 512,
            -18.0, 26, 75, 4, 5, 11.72, 1.30, 3.40, 5.0, 2.0, 20.0, 1, 0, 60, 0, 0, 1, 0, 0, 5, try_.buffer_info()[0])
print("\n=== 2. system_sounds b=288..980 (step 32) ===")
for b in range(288, 990, 32):
    Lo = block_L(xy, ry, b); Ls = block_L(xy, yy, b)
    d1, d2, d3, li = try_[b*4:b*4+4]
    lo_s = f"{Lo:8.4f}" if Lo is not None else "    None"
    ls_s = f"{Ls:8.4f}" if Ls is not None else "    None"
    er_s = f"{Ls-Lo:+7.4f}" if (Lo is not None and Ls is not None) else "   None"
    print(f"  b={b:4d} (k={b/8:5.1f}): L_ora={lo_s}  L_sim={ls_s} ({er_s}) | d1={d1:7.3f} d2={d2:7.3f} d3={d3:7.3f} LI={li:7.3f}")

# 3. Inspect music_synth b=530..548 block-by-block!
xm = array.array("f"); xm.frombytes((oracle.CAPTURES_DIR / "music_synth_v100_Poff" / "00_in.f32").read_bytes())
rm = array.array("f"); rm.frombytes((oracle.CAPTURES_DIR / "music_synth_v100_Poff" / "01_Norm.f32").read_bytes())
ym = array.array("f", [0.0]*len(xm))
trm = array.array("d", [0.0]*(((len(xm)//2)//512 + 1)*4))
lib.run_sim(xm.buffer_info()[0], ym.buffer_info()[0], len(xm)//2, 512,
            -18.0, 26, 75, 4, 5, 11.72, 1.30, 3.40, 5.0, 2.0, 20.0, 1, 0, 60, 0, 0, 1, 0, 0, 5, trm.buffer_info()[0])
print("\n=== 3. music_synth b=532..550 every block ===")
for b in range(532, 550):
    Lo = block_L(xm, rm, b); Ls = block_L(xm, ym, b)
    s0 = b*512; p512 = sum(xm[2*i]**2 + xm[2*i+1]**2 for i in range(s0, s0+512))/512.0
    print(f"  b={b:3d}: L_in={10*math.log10(max(p512,1e-18)):6.2f}  L_ora={Lo:8.4f}  L_sim={Ls:8.4f} ({Ls-Lo:+.4f})")
