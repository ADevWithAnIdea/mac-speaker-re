import array, ctypes, math, subprocess, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
src = open(f"{SCR}/p179_b3.c").read()

# Add cdf_mode == 4: continuous interpolated CDF at L_I (j < b_I gets 1.0, j == b_I gets (L_I - (L_b - 0.05))/0.1 clamped [0,1])
# Add cdf_mode == 5: half-bin (j < b_I gets 1.0, j == b_I gets 0.5)
src2 = src.replace(
    """                        if (cdf_mode == 3) { if (j < b_I) Wle += hist_w[j]; }
                        else { if (j <= b_I) Wle += hist_w[j]; }""",
    """                        if (cdf_mode == 3) { if (j < b_I) Wle += hist_w[j]; }
                        else if (cdf_mode == 4) {
                            if (j < b_I) Wle += hist_w[j];
                            else if (j == b_I) {
                                double Lb = -70.0 + 0.1 * (double)j;
                                double f = (L_I - (Lb - 0.05)) * 10.0;
                                if (f < 0.0) f = 0.0; if (f > 1.0) f = 1.0;
                                Wle += f * hist_w[j];
                            }
                        } else if (cdf_mode == 5) {
                            if (j < b_I) Wle += hist_w[j];
                            else if (j == b_I) Wle += 0.5 * hist_w[j];
                        } else { if (j <= b_I) Wle += hist_w[j]; }"""
)
open(f"{SCR}/p186_b3.c", "w").write(src2)
subprocess.check_call([
    "clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm",
    f"{SCR}/p186_b3.c", "-o", f"{SCR}/p186_b3.dylib"
])
lib = ctypes.CDLL(f"{SCR}/p186_b3.dylib")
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
data512 = {}
for c in CLIPS:
    x = array.array("f"); x.frombytes((oracle.CAPTURES_DIR / f"{c}_v100_Poff" / "00_in.f32").read_bytes())
    r = array.array("f"); r.frombytes((oracle.CAPTURES_DIR / f"{c}_v100_Poff" / "01_Norm.f32").read_bytes())
    data512[c] = (x, r)

print("=== 5-track SNR (bs=512) ===")
for cm, cname in [(1, "le  "), (3, "lt  "), (4, "frac"), (5, "half")]:
    for r0, r1 in [(1.25, 3.25), (1.20, 3.20), (1.10, 3.10), (1.00, 3.00)]:
        snrs = []
        for c in CLIPS:
            x, ref = data512[c]
            y = array.array("f", [0.0]*len(x))
            lib.run_sim(x.buffer_info()[0], y.buffer_info()[0], len(x)//2, 512,
                        -18.0, 26, 75, 4, 5, 11.72, r0, r1, 5.0, 2.0, 20.0, 1, 0, 60, 0, 0, cm, 0, 0, 5, 0)
            snrs.append(snr_db(y, ref))
        print(f"  {cname} R=[{r0:4.2f},{r1:4.2f}] | " + " ".join(f"{s:6.2f}" for s in snrs) + f" | mean={sum(snrs)/5:6.2f}")

# Check DS4 (-14(240)->-34) for frac vs le vs lt!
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
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0)
N = 360 * 4096
x4 = array.array("f", [0.0]*(2*N))
for i in range(N):
    amp = a14 if i < 240*4096 else a34
    v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
    x4[2*i] = v; x4[2*i+1] = v
yo4 = oracle.run_box("Norm", x4, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
print("\n=== DS4 (-14(240)->-34) check: le vs lt vs frac vs half (R=[1.20, 3.20]) ===")
for cm, cname in [(1, "le"), (3, "lt"), (4, "frac"), (5, "half")]:
    ys4 = array.array("f", [0.0]*len(x4))
    lib.run_sim(x4.buffer_info()[0], ys4.buffer_info()[0], N, 512,
                -14.0, 26, 75, 4, 5, 11.72, 1.20, 3.20, 5.0, 2.0, 20.0, 1, 0, 60, 0, 0, cm, 0, 0, 5, 0)
    me = max(abs(get_L4k(x4, ys4, 240+dk) - get_L4k(x4, yo4, 240+dk)) for dk in [25, 45, 65, 80, 100, 115])
    print(f"  {cname:5s}: dk25={get_L4k(x4,ys4,265)-get_L4k(x4,yo4,265):+.4f}  dk65={get_L4k(x4,ys4,305)-get_L4k(x4,yo4,305):+.4f}  max_err={me:.4f} dB")
