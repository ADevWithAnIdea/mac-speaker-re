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
    s0 = b*512 + 320; s1 = (b+1)*512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-4]
    if len(gs) < 4: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

scratch = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
lib = ctypes.CDLL(f"{scratch}/p124_asym.dylib")
lib.run_asym.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
]

for clip in ["music_synth", "speech", "step_transients", "stepped_pink", "system_sounds"]:
    d = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(d / "00_in.f32")
    ref = oracle.read_f32(d / "01_Norm.f32")
    out = array.array("f", [0.0]*len(xin))
    lib.run_asym(
        ctypes.cast(xin.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        len(xin)//2, 512, 15.0, 5.0, 2.0, 25.0, 75, 26, 1, 0, 0
    )
    cmp = oracle.compare_f32(ref, out)
    nb = (len(xin)//2) // 512
    errs = []
    for b in range(nb):
        lo = get_L512(xin, ref, b); lm = get_L512(xin, out, b)
        if lo is not None and lm is not None:
            errs.append((b, lo, lm, lm - lo))
    print(f"\n=== {clip} (SNR={cmp['snr_db']:.2f} dB, max_abs={cmp['max_abs']:.3e}) ===")
    for b, lo, lm, e in errs[::32]:
        print(f"  b={b:4d} ({b*512/SR:5.2f}s): ora={lo:8.3f}  our={lm:8.3f}  err={e:+7.3f}")
    worst = sorted(errs, key=lambda t: abs(t[3]), reverse=True)[:5]
    print("  WORST:", "  ".join(f"b{b}(o={lo:.2f},m={lm:.2f},e={e:+.2f})" for b, lo, lm, e in worst))
