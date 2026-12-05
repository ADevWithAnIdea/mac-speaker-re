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
def get_L4k(x, y, k):
    s1 = (k + 1) * 4096; s0 = s1 - 128
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-6]
    if not gs: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

print("=== 1. p28=-18 -> const -40 dBFS: default vs VAD(p45=1,2,5,10) ===")
N = 130 * 4096
a40 = 10.0**(-40.0/20.0)
x = array.array("f", [0.0]*(2*N))
for i in range(N):
    v = math.sin(2.0*math.pi*1000.0*i/SR) * a40
    x[2*i] = v; x[2*i+1] = v

for name, ov in [
    ("default",       [("Norm", 28, -18.0)]),
    ("VAD p45=1s",    [("Norm", 28, -18.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 1.0)]),
    ("VAD p45=2s",    [("Norm", 28, -18.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 2.0)]),
    ("VAD p45=5s",    [("Norm", 28, -18.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)]),
    ("VAD p45=10s",   [("Norm", 28, -18.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 10.0)]),
]:
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=ov)
    vals = [get_L4k(x, y, k) for k in [25, 30, 40, 50, 60, 80, 100, 120]]
    print(f"  {name:12s}: " + " ".join(f"k{k}:{v:7.3f}" for k, v in zip([25,30,40,50,60,80,100,120], vals)))

print("\n=== 2. INVERT 1-POLE dB SMOOTHER ON VAD p45=1,2,5,10 FOR p28=-18 -> -40 ===")
dt = 4096.0 / SR
for p45 in [1.0, 2.0, 5.0, 10.0]:
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, p45)])
    c = 1.0 - math.exp(-dt / p45)
    row = f"  p45={p45:4.1f}s: "
    for k in [30, 40, 50, 60, 80, 100, 120]:
        L0 = get_L4k(x, y, k-1); L1 = get_L4k(x, y, k)
        Lin = L0 + (L1 - L0) / c
        row += f"k{k}:{Lin:7.3f} "
    print(row)

print("\n=== 3. FINE SWEEP OF (w_init, tau_up, tau_dn, pmin) ON ALL 5 TRACKS ===")
scratch = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
lib = ctypes.CDLL(f"{scratch}/p124_asym.dylib")
lib.run_asym.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
]
clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
data = {c: (oracle.read_f32(oracle.CAPTURES_DIR / f"{c}_v100_Poff/00_in.f32"),
            oracle.read_f32(oracle.CAPTURES_DIR / f"{c}_v100_Poff/01_Norm.f32")) for c in clips}

for wi, tup, tdn, w512, d512, pmin, gmode in [
    (12.0, 5.0, 2.0, 75, 26, 11, 0),
    (10.0, 5.0, 2.0, 75, 26, 11, 0),
    (10.0, 5.0, 2.0, 64, 16, 11, 0),
    (12.0, 5.0, 2.0, 64, 16, 1,  0),
    (14.0, 5.0, 2.0, 64, 16, 1,  0),
    (15.0, 5.0, 2.0, 64, 16, 1,  0),
    (15.0, 5.0, 2.2, 64, 16, 1,  0),
    (15.0, 5.0, 1.8, 64, 16, 1,  0),
    (15.0, 5.5, 2.0, 64, 16, 1,  0),
]:
    snrs = []; parts = []
    for c in clips:
        xin, ref = data[c]
        out = array.array("f", [0.0]*len(xin))
        lib.run_asym(
            ctypes.cast(xin.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
            len(xin)//2, 512, wi, tup, tdn, 25.0, w512, d512, pmin, 0, gmode
        )
        s = oracle.compare_f32(ref, out)["snr_db"]
        snrs.append(s); parts.append(f"{c[:4]}={s:5.2f}")
    print(f"  wi={wi:4.1f} tu={tup:3.1f} td={tdn:3.1f} w{w512} d{d512} p{pmin:2d}: mean={sum(snrs)/5:5.2f} | " + " ".join(parts))
