import array, ctypes, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
lib = ctypes.CDLL(f"{SCR}/p145_cdf_b3.dylib")
lib.run_sim.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int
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
    gs = []
    for i in range(s0, s1):
        if i >= 144 and abs(x[2*(i-144)]) > 1e-5:
            gs.append(y[2*i] / x[2*(i-144)])
    if len(gs) < 8: return None
    gs.sort()
    g = gs[len(gs)//2]
    if g <= 0: return None
    return inv_curve(20.0 * math.log10(g))

CLIPS = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
for c in CLIPS:
    x = array.array("f"); x.frombytes((oracle.CAPTURES_DIR / f"{c}_v100_Poff" / "00_in.f32").read_bytes())
    ref = array.array("f"); ref.frombytes((oracle.CAPTURES_DIR / f"{c}_v100_Poff" / "01_Norm.f32").read_bytes())
    y = array.array("f", [0.0]*len(x))
    lib.run_sim(x.buffer_info()[0], y.buffer_info()[0], len(x)//2, 512,
                -18.0, 26, 75, 4, 5, 11.0, 1.30, 3.40, 5.0, 2.0, 22.0, 0, 5, 1)
    nblk = (len(x)//2) // 512
    # Compute per-512-block squared error and L_ora vs L_sim!
    errs = []
    tot_se = 0.0
    for b in range(nblk):
        se = 0.0
        for i in range(b*512, (b+1)*512):
            d0 = y[2*i] - ref[2*i]; d1 = y[2*i+1] - ref[2*i+1]
            se += d0*d0 + d1*d1
        tot_se += se
        Lo = block_L(x, ref, b)
        Ls = block_L(x, y, b)
        errs.append((se, b, Lo, Ls))
    print(f"\n=== {c} (nblk={nblk}, total_se={tot_se:.4e}) ===")
    # Show top 10 worst blocks by SE, plus timeline every ~50 blks
    top = sorted(errs, key=lambda t: -t[0])[:8]
    print("  TOP WORST BLOCKS:")
    for se, b, Lo, Ls in top:
        lo_s = f"{Lo:8.4f}" if Lo is not None else "    None"
        ls_s = f"{Ls:8.4f}" if Ls is not None else "    None"
        df_s = f"{Ls-Lo:+8.4f}" if (Lo is not None and Ls is not None) else "    None"
        print(f"    b={b:4d} (k={b/8:6.2f}): pct_se={100*se/max(tot_se,1e-30):5.1f}%  L_ora={lo_s}  L_sim={ls_s}  err={df_s}")
    print("  TIMELINE:")
    step = max(1, nblk // 20)
    for b in range(0, nblk, step):
        _, _, Lo, Ls = errs[b]
        if Lo is None or Ls is None: continue
        print(f"    b={b:4d} (k={b/8:6.2f}): L_ora={Lo:8.4f}  L_sim={Ls:8.4f}  err={Ls-Lo:+8.4f}")
