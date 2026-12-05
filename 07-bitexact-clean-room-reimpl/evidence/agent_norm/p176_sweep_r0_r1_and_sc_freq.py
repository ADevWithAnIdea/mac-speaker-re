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

def snr_db(y, ref):
    num = den = 0.0
    for a, b in zip(y, ref):
        num += b * b; d = a - b; den += d * d
    return 10.0 * math.log10(num / max(den, 1e-30))

CLIPS = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
data = {}
for c in CLIPS:
    x = array.array("f"); x.frombytes((oracle.CAPTURES_DIR / f"{c}_v100_Poff" / "00_in.f32").read_bytes())
    r = array.array("f"); r.frombytes((oracle.CAPTURES_DIR / f"{c}_v100_Poff" / "01_Norm.f32").read_bytes())
    data[c] = (x, r)

print("=== Sec 1: Sweep (r0, r1) on all 5 real tracks (W=11.72, p174) ===")
for r0, r1 in [(1.30, 3.40), (1.20, 3.20), (1.10, 3.10), (1.00, 3.00), (0.80, 2.80), (0.50, 2.50), (0.25, 2.00), (0.00, 1.50), (0.00, 3.00), (0.50, 3.00)]:
    snrs = []
    for c in CLIPS:
        x, ref = data[c]
        y = array.array("f", [0.0]*len(x))
        lib.run_sim(x.buffer_info()[0], y.buffer_info()[0], len(x)//2, 512,
                    -18.0, 26, 75, 4, 5, 11.72, r0, r1, 5.0, 2.0, 20.0, 1, 0, 60, 0, 0, 1, 0, 0, 5, 0)
        snrs.append(snr_db(y, ref))
    print(f"  R=[{r0:4.2f}, {r1:4.2f}] | " + " ".join(f"{s:6.2f}" for s in snrs) + f" | mean={sum(snrs)/5:6.2f}")

# Sec 2: Measure exact sidechain frequency response on 0 dBFS sine waves (10 blks of 512 -> read L_det1 = L_fast - 8.0)!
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
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-4]
    if len(gs) < 8: return None
    gs.sort()
    return inv_curve(20.0 * math.log10(max(gs[len(gs)//2], 1e-12)))

print("\n=== Sec 2: Sidechain weighting filter freq response check (Oracle vs Sim, 0 dBFS sine, b=25) ===")
for freq in [40, 60, 80, 100, 150, 250, 500, 1000, 2000, 4000, 8000]:
    N = 30 * 512
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        v = math.sin(2.0*math.pi*freq*i/SR)
        x[2*i] = v; x[2*i+1] = v
    yo = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -24.0)])
    ys = array.array("f", [0.0]*(2*N))
    lib.run_sim(x.buffer_info()[0], ys.buffer_info()[0], N, 512,
                -24.0, 26, 75, 4, 5, 11.72, 1.30, 3.40, 5.0, 2.0, 20.0, 1, 0, 60, 0, 0, 1, 0, 0, 5, 0)
    Lo = block_L(x, yo, 25); Ls = block_L(x, ys, 25)
    print(f"  f={freq:5d} Hz: L_ora={Lo:9.5f}  L_sim={Ls:9.5f}  err={Ls-Lo:+.6f} dB")
