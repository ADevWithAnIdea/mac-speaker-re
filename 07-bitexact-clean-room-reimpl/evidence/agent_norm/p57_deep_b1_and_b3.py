import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
DC = 1.0 / 65536.0

# 0. Print key AID37_general Norm param values
p_norm = oracle.get_box_params_by_name("AID37_general", "Norm")
print("=== 0. KEY AID37_general Norm PARAMS ===")
for k in sorted(p_norm.keys()):
    if any(w in k.lower() for w in ["algo", "reset", "vad", "release", "peak", "gain", "target", "range", "hp", "lp", "weight", "voice", "curve", "hold", "agc", "comp", "look"]):
        print(f"  {k:48s} = {p_norm[k]}")

def eval_curve(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(x):
        if x <= T - (M + U): return M
        if x <= T: return (-M / (M + U)) * (x - T)
        return (-(abs(T) - D) / abs(T)) * (x - T)
    u = (L - T) / 5.5
    k = int(math.floor(u))
    t = u - k
    w0 = ((1.0 - t) ** 3) / 6.0
    w1 = (3.0 * t**3 - 6.0 * t**2 + 4.0) / 6.0
    w2 = (-3.0 * t**3 + 3.0 * t**2 + 3.0 * t + 1.0) / 6.0
    w3 = (t ** 3) / 6.0
    return (w0 * pwl(T + 5.5 * (k - 1)) + w1 * pwl(T + 5.5 * k)
          + w2 * pwl(T + 5.5 * (k + 1)) + w3 * pwl(T + 5.5 * (k + 2)))

def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if eval_curve(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

# 1. Branch 1: exact per-block (bs=64, 512) L_ref vs L_pred on 1 kHz 0 dBFS onset (first 16 blocks of 64)
print("\n=== 1. BRANCH 1 PER-BLOCK ERROR (bs=64, 1 kHz 0 dBFS mono + DC on R) ===")
n = 2048
x = array.array("f", [0.0] * (2 * n))
for i in range(n):
    x[2 * i] = math.sin(2.0 * math.pi * 1000.0 * i / SR)
    x[2 * i + 1] = DC
y_ref = oracle.run_box("Norm", x, 2, block_size=64)
y_prd = Stage01Norm.from_introspect("Norm").process_interleaved(x, 2, 64)
# Invert the exact 200 Hz 1st-order smoother on R channel (constant DC after sample 144!)
k200 = math.tan(math.pi * 200.0 / SR)
b0 = struct.unpack("f", struct.pack("f", k200 / (1.0 + k200)))[0]
a1 = struct.unpack("f", struct.pack("f", (k200 - 1.0) / (1.0 + k200)))[0]
# On chunk b (starting at frame 64*b >= 144): g[i] = y_R[i]/DC; g[i] + a1*g[i-1] = b0*(u[i] + u[i-1])
# Since u is constant across chunk b (for i inside chunk b, i > chunk_start): u = (g[i] + a1*g[i-1]) / (2*b0)!
for blk in range(3, 20):
    i = blk * 64 + 32 # middle of block (well after 144)
    gr = y_ref[2 * i + 1] / DC; gr_m1 = y_ref[2 * (i - 1) + 1] / DC
    gp = y_prd[2 * i + 1] / DC; gp_m1 = y_prd[2 * (i - 1) + 1] / DC
    ur = (gr + a1 * gr_m1) / (2.0 * b0)
    up = (gp + a1 * gp_m1) / (2.0 * b0)
    Lr = inv_curve(20.0 * math.log10(ur))
    Lp = inv_curve(20.0 * math.log10(up))
    print(f"  blk={blk:2d} (n={blk*64:4d}): L_ref={Lr:9.5f} L_prd={Lp:9.5f} dL={Lr-Lp:+.6f} dB | u_ref={ur:.8f} u_prd={up:.8f}")

# 2. Branch 3: silence timeout test (-14 dBFS 2s -> silence T_sil s -> -24 dBFS 2s)
print("\n=== 2. RESET TIMEOUT PROBE (-14 dBFS 2s -> silence T_sil s -> -24 dBFS 2s) ===")
def extract_L_blk512(xin, yout, b):
    s0 = b * 512 + 384; s1 = (b + 1) * 512
    gs = [yout[2*(i+144)] / xin[2*i] for i in range(s0, s1) if abs(xin[2*i]) > 1e-5]
    if len(gs) < 10: return None
    gs.sort()
    return inv_curve(20.0 * math.log10(max(gs[len(gs)//2], 1e-12)))

a14 = 10.0 ** (-14.0 / 20.0)
a24 = 10.0 ** (-24.0 / 20.0)
for T_sil in [2, 4, 6, 7, 8, 9, 10]:
    N = SR * (2 + T_sil + 2)
    xs = array.array("f", [0.0] * (2 * N))
    for i in range(N):
        if i < SR * 2: amp = a14
        elif i < SR * (2 + T_sil): amp = 0.0
        else: amp = a24
        if amp > 0.0:
            v = math.sin(2.0 * math.pi * 1000.0 * i / SR) * amp
            xs[2 * i] = v; xs[2 * i + 1] = v
    ys = oracle.run_box("Norm", xs, 2, block_size=512)
    b0 = ((2 + T_sil) * SR) // 512
    vals = [extract_L_blk512(xs, ys, b0 + db) for db in [0, 1, 2, 3, 4, 5, 8, 16, 32]]
    vs = " ".join(f"{v:7.3f}" if v is not None else "   None" for v in vals)
    print(f"  T_sil={T_sil:2d}s: {vs}")

# 3. Branch 3: override param 29 (reset timeout) and param 45 (integrated loudness release time VAD mode)
print("\n=== 3. PARAM OVERRIDE PROBE (-14 dBFS 10s -> -24 dBFS 15s) ===")
N = SR * 25
xs = array.array("f", [0.0] * (2 * N))
for i in range(N):
    amp = a14 if i < SR * 10 else a24
    v = math.sin(2.0 * math.pi * 1000.0 * i / SR) * amp
    xs[2 * i] = v; xs[2 * i + 1] = v
for label, ov in [
    ("default (p29=8, p45=10)", None),
    ("p29=2 (reset timeout)  ", [("Norm", 29, 2.0)]),
    ("p29=60 (reset timeout) ", [("Norm", 29, 60.0)]),
    ("p45=5  (VAD rel time)  ", [("Norm", 45, 5.0)]),
    ("p45=30 (VAD rel time)  ", [("Norm", 45, 30.0)]),
    ("p35=1,p34=0 (VAD=0)    ", [("Norm", 35, 1.0), ("Norm", 34, 0.0)]),
]:
    ys = oracle.run_box("Norm", xs, 2, block_size=512, overrides=ov)
    b0 = (10 * SR) // 512
    vals = [extract_L_blk512(xs, ys, b0 + int(dt * SR // 512)) for dt in [0, 2, 4, 6, 8, 10, 12, 14]]
    vs = " ".join(f"{v:7.3f}" if v is not None else "   None" for v in vals)
    print(f"  {label}: {vs}")
