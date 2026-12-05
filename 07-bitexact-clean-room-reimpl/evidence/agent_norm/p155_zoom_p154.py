import array, ctypes, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
lib = ctypes.CDLL(f"{SCR}/p154_b3.dylib")
lib.run_sim.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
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
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    if len(gs) < 8: return None
    gs.sort()
    g = gs[len(gs)//2]
    return inv_curve(20.0 * math.log10(g)) if g > 0 else None

for c in ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]:
    x = array.array("f"); x.frombytes((oracle.CAPTURES_DIR / f"{c}_v100_Poff" / "00_in.f32").read_bytes())
    ref = array.array("f"); ref.frombytes((oracle.CAPTURES_DIR / f"{c}_v100_Poff" / "01_Norm.f32").read_bytes())
    y = array.array("f", [0.0]*len(x))
    lib.run_sim(x.buffer_info()[0], y.buffer_info()[0], len(x)//2, 512,
                -18.0, 26, 75, 4, 5, 11.72, 1.30, 3.40, 5.0, 2.0, 20.0, 1, 0, 3, 0, 1, 1, 0)
    nblk = (len(x)//2) // 512
    errs = []
    tot_se = 0.0
    for b in range(nblk):
        se = 0.0
        for i in range(b*512, (b+1)*512):
            d0 = y[2*i]-ref[2*i]; d1 = y[2*i+1]-ref[2*i+1]
            se += d0*d0 + d1*d1
        tot_se += se
        errs.append((se, b, block_L(x, ref, b), block_L(x, y, b)))
    print(f"\n=== {c} (total_se={tot_se:.4e}) ===")
    for se, b, Lo, Ls in sorted(errs, key=lambda t: -t[0])[:6]:
        if Lo is None or Ls is None: continue
        print(f"  WORST b={b:4d} (k={b/8:6.2f}): pct={100*se/max(tot_se,1e-30):5.1f}%  L_ora={Lo:8.4f}  L_sim={Ls:8.4f}  err={Ls-Lo:+8.4f}")
    # Also find FIRST block where |err| > 0.05 dB!
    for _, b, Lo, Ls in errs:
        if Lo is not None and Ls is not None and abs(Ls - Lo) > 0.05:
            print(f"  FIRST >0.05dB at b={b:4d} (k={b/8:6.2f}): L_ora={Lo:8.4f}  L_sim={Ls:8.4f}  err={Ls-Lo:+8.4f}")
            # Print 6 blocks around it
            for b2 in range(max(0, b-4), min(nblk, b+10)):
                _, _, Lo2, Ls2 = errs[b2]
                if Lo2 is not None and Ls2 is not None:
                    print(f"    b={b2:4d} (k={b2/8:6.2f}): L_ora={Lo2:8.4f}  L_sim={Ls2:8.4f}  err={Ls2-Lo2:+8.4f}")
            break
