import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
sys.path.insert(0, "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
import oracle

SR = 48000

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

def extract_L_4096(x, y):
    n_frames = len(x) // 2
    n_4k = n_frames // 4096
    out = []
    for k in range(n_4k):
        s0 = k * 4096 + 384; s1 = k * 4096 + 512
        if s1 + 144 > n_frames: out.append(None); continue
        gs = [y[2*(i+144)] / x[2*i] for i in range(s0, s1) if abs(x[2*i]) > 1e-5]
        if len(gs) < 10: out.append(None); continue
        gs.sort()
        out.append(inv_curve(20.0 * math.log10(max(gs[len(gs)//2], 1e-12))))
    return out

# === 1. TINY 3 dB STEP (-14 -> -17 dBFS) & 6 dB (-14 -> -20) & 20 dB (-14 -> -34) ===
print("=== 1. STEP-DOWN SIZE SWEEP: -14 dBFS (T_on=20s) -> L_lo (16s) ===")
for L_lo in [-17.0, -20.0, -24.0, -30.0, -34.0]:
    T_on = 20
    N = SR * (T_on + 16)
    a1 = 10.0**(-14.0/20.0); a2 = 10.0**(L_lo/20.0)
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        amp = a1 if i < SR*T_on else a2
        v = math.sin(2.0*math.pi*1000.0*i/SR)*amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512)
    L4 = extract_L_4096(x, y)
    k0 = (T_on * SR) // 4096
    pts = []
    for ds in [0, 1, 2, 3, 4, 6, 8, 10, 12, 14, 15]:
        ki = k0 + int(round(ds * SR / 4096))
        pts.append(f"+{ds:2d}s:{L4[ki]:7.3f}" if ki < len(L4) and L4[ki] is not None else f"+{ds:2d}s:   None")
    print(f"  -> {L_lo:5.1f}: " + " ".join(pts))

# === 2. BLOCK-BY-BLOCK ON TINY 3 dB STEP (-14 -> -17 dBFS) FOR T_on = 4, 12, 16, 20, 30s ===
print("\n=== 2. TINY 3 dB STEP (-14 -> -17 dBFS) ACROSS T_on = 4, 10, 15, 16, 17, 18, 24s ===")
for T_on in [4, 10, 15, 16, 17, 18, 24]:
    N = SR * (T_on + 16)
    a1 = 10.0**(-14.0/20.0); a2 = 10.0**(-17.0/20.0)
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        amp = a1 if i < SR*T_on else a2
        v = math.sin(2.0*math.pi*1000.0*i/SR)*amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512)
    L4 = extract_L_4096(x, y)
    k0 = (T_on * SR) // 4096
    pts = [f"{L4[k0 + int(round(ds*SR/4096))]:7.3f}" for ds in [0, 2, 4, 6, 8, 10, 12, 14]]
    print(f"  T={T_on:2d}s: " + " ".join(pts))

# === 3. MUSIC_SYNTH NON-%8 UPWARD JUMPS AT EVERY SINGLE 512-BLOCK (b=605..666 and b=792..852) ===
print("\n=== 3. MUSIC_SYNTH EVERY-BLOCK TRACE AROUND b=605..666 AND b=792..852 ===")
cap_dir = oracle.CAPTURES_DIR / "music_synth_v100_Poff"
xin = oracle.read_f32(cap_dir / "00_in.f32")
yref = oracle.read_f32(cap_dir / "01_Norm.f32")
# Use exact smoother inversion at every 512-block!
import struct
k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = struct.unpack("f", struct.pack("f", k200 / (1.0 + k200)))[0]
a1_200 = struct.unpack("f", struct.pack("f", (k200 - 1.0) / (1.0 + k200)))[0]

def get_Lref_blk(xin, yref, b):
    # Estimate u[b] on the second half of block b (frames b*512+256 .. (b+1)*512) using exact smoother inverse
    # Wait: y[i+144] = g[i+144] * x[i]! So block b's gain u[b] is applied to y[b*512 .. (b+1)*512] -> x[b*512-144 .. (b+1)*512-144]!
    # Careful! In stage01_norm.c: g_buf[0..511] multiplies delay_buf (x[pos+i-144]) and writes out2[pos+i]!
    # So g[pos+i] = y[pos+i] / x[pos+i-144]!!
    gs = []
    for i in range(b * 512 + 256, (b + 1) * 512):
        if i - 144 < 0: continue
        xv = xin[2 * (i - 144)]
        if abs(xv) > 1e-3:
            gs.append(yref[2 * i] / xv)
    if len(gs) < 10: return None
    gs.sort()
    return inv_curve(20.0 * math.log10(max(gs[len(gs)//2], 1e-12)))

for lo_b, hi_b in [(605, 622), (653, 668), (793, 804), (841, 852)]:
    print(f"  --- blocks {lo_b}..{hi_b} ---")
    prev = None
    for b in range(lo_b, hi_b):
        Lr = get_Lref_blk(xin, yref, b)
        # RMS of input block b (x[b*512..(b+1)*512])
        p_in = sum(xin[2*i]**2 + xin[2*i+1]**2 for i in range(b*512, (b+1)*512)) / 512.0
        Lin = 10.0 * math.log10(max(p_in, 1e-18))
        dL = (Lr - prev) if (Lr is not None and prev is not None) else 0.0
        mark = " <--- JUMP" if abs(dL) > 0.05 else ""
        print(f"    b={b:4d} (b%8={b%8}) Lin={Lin:6.2f} L_ref={Lr:8.4f} dL={dL:+7.4f}{mark}")
        prev = Lr
