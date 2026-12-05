import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
DC = 1.0 / 65536.0
def f32(x): return struct.unpack("f", struct.pack("f", x))[0]

def pwl_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    if L <= T: return -(M / (M + U)) * (L - T)
    return -((abs(T) - D) / abs(T)) * (L - T)
def bsp3_d(u):
    a = abs(u)
    if a < 1.0: return (2.0/3.0) - a*a + 0.5*a*a*a
    if a < 2.0: t = 2.0 - a; return (t*t*t)/6.0
    return 0.0
def eval_d(L):
    h = 5.5; T = -12.0; k0 = int(math.floor((L - T) / h))
    return sum(pwl_d(T + k*h) * bsp3_d((L - (T + k*h)) / h) for k in range(k0 - 1, k0 + 3))
def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def get_L512(x, y, b):
    # On block b (frames b*512 .. (b+1)*512), y[i] = g[i] * x[i-144]
    s0 = b * 512 + 384; s1 = (b + 1) * 512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    if len(gs) < 10: return None
    gs.sort()
    return inv_curve(20.0 * math.log10(max(gs[len(gs)//2], 1e-12)))

# === 1. BRANCH 2 EXACT ISOLATION: -10 dBFS (2s) -> -25 dBFS (6s), measure exact tau_b2 & MED_WIN_LEN ===
print("=== 1. BRANCH 2 EXACT ISOLATION: const -24 dBFS (from t=0, L_init=-18, where B2 wins!) ===")
# Wait: at const -24 dBFS from t=0: L_init=-18 -> B2 releases from -18.0 toward -23.3348!
# Check EVERY 512-sample block b=40..70 (exact median transition block!) and b=100..300 (exact tau_b2!)
N = SR * 5
a24 = 10.0**(-24.0/20.0)
x = array.array("f", [0.0]*(2*N))
for i in range(N):
    v = math.sin(2.0*math.pi*1000.0*i/SR) * a24
    x[2*i] = v; x[2*i+1] = v
y = oracle.run_box("Norm", x, 2, block_size=512)
print("  Exact B2 start block (const -24 dBFS from L_init=-18):")
for b in range(44, 62):
    Lv = get_L512(x, y, b)
    print(f"    b={b:3d}: L={Lv:10.6f}")
print("  Exact B2 release ratio (b=150..350 step 20, L_inf=-23.33481):")
L_inf = -23.33481
prev_d = None
for b in range(150, 360, 20):
    Lv = get_L512(x, y, b)
    dist = Lv - L_inf
    if prev_d is not None and dist > 0.01:
        rat20 = dist / prev_d
        tau = -(20.0 * 512.0 / SR) / math.log(rat20)
        print(f"    b={b:3d} ({b*512/SR:5.2f}s): L={Lv:9.5f} dist={dist:8.5f} rat20={rat20:.6f} => tau_b2={tau:.6f} s")
    else:
        print(f"    b={b:3d} ({b*512/SR:5.2f}s): L={Lv:9.5f} dist={dist:8.5f}")
    prev_d = dist

# === 2. VAD OVERRIDE CHECK ON REAL CLIPS (Does param 35/34 change system_sounds / speech / music_synth?) ===
print("\n=== 2. VAD OVERRIDE CHECK (p35=0 default vs p35=1,p34=1 vs p35=1,p34=0) ===")
for clip in ["system_sounds", "speech", "music_synth"]:
    cap_dir = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(cap_dir / "00_in.f32")
    y_def = oracle.read_f32(cap_dir / "01_Norm.f32")
    y_v1 = oracle.run_box("Norm", xin, 2, block_size=512, overrides=[("Norm", 35, 1.0), ("Norm", 34, 1.0)])
    cmp = oracle.compare_f32(y_def, y_v1)
    print(f"  {clip:15s} (p35=1,p34=1 vs default): SNR={cmp['snr_db']:6.2f} dB, max_abs={cmp['max_abs']:.3e}, diffs={cmp['diffs']}/{cmp['n']}")

# === 3. PURE BRANCH 3 PULSE IMPULSE RESPONSE (-18 dBFS steady with a single pulse of -14 dBFS of length K 4096-blks!) ===
print("\n=== 3. PURE BRANCH 3 PULSE IMPULSE RESPONSE (p28=-25, -18 dBFS base, pulse of -12 dBFS at t=4s for K 4096-blks) ===")
# Wait: at t=0..4s (-18 dBFS), let L settle near -18 (actually -18 from p28=-25 rises to -19.342 due to L_up_cap!)
# Better: start at p28=-12, play -14 dBFS for 4s (settled at -14.0!), then drop to -18.0 dBFS forever,
# OR play -14 for K blocks at t=0 (p28=-18) then -18 forever!
# Even cleaner: p28=-14! Play -14 for K blocks (K = 1, 5, 10, 20, 50, 100), then -18 for 16s!
for K in [1, 5, 10, 20, 50, 100]:
    N_p = K * 4096 + SR * 16
    a14 = 10.0**(-14.0/20.0); a18 = 10.0**(-18.0/20.0)
    xp = array.array("f", [0.0]*(2*N_p))
    for i in range(N_p):
        amp = a14 if i < K * 4096 else a18
        v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
        xp[2*i] = v; xp[2*i+1] = v
    yp = oracle.run_box("Norm", xp, 2, block_size=512, overrides=[("Norm", 28, -25.0)])
    # Print L at t_pulse_end + 0, 2, 4, 6, 8, 10, 12, 14s
    b0 = K * 8
    pts = []
    for ds in [0, 2, 4, 6, 8, 10, 12, 14]:
        bi = b0 + int(ds * SR // 512)
        Lv = get_L512(xp, yp, bi)
        pts.append(f"+{ds:2d}s:{Lv:7.3f}" if Lv is not None else f"+{ds:2d}s:   None")
    print(f"  K={K:3d} blks ({K*4096/SR:4.2f}s): " + " ".join(pts))
