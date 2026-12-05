import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
DC = 1.0 / 65536.0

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
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if eval_curve(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = struct.unpack("f", struct.pack("f", k200 / (1.0 + k200)))[0]
a1_200 = struct.unpack("f", struct.pack("f", (k200 - 1.0) / (1.0 + k200)))[0]

# 1. Frequency sweep on Branch 1 steady-state (t=0.2..0.3s, 0 dBFS mono + DC on R) -> measure exact dL(freq)!
print("=== 1. BRANCH 1 FREQUENCY RESPONSE ERROR (0 dBFS mono sine, t=0.25s, bs=64) ===")
n = 16384
for freq in [100.0, 200.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 12000.0]:
    x = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        x[2 * i] = math.sin(2.0 * math.pi * freq * i / SR)
        x[2 * i + 1] = DC
    yr = oracle.run_box("Norm", x, 2, block_size=64)
    yp = Stage01Norm.from_introspect("Norm").process_interleaved(x, 2, 64)
    # Check blk = 200 (t=0.267s, well settled in Branch 1)
    i = 200 * 64 + 32
    ur = (yr[2*i+1]/DC + a1_200*(yr[2*(i-1)+1]/DC)) / (2.0 * b0_200)
    up = (yp[2*i+1]/DC + a1_200*(yp[2*(i-1)+1]/DC)) / (2.0 * b0_200)
    Lr = inv_curve(20.0 * math.log10(ur))
    Lp = inv_curve(20.0 * math.log10(up))
    cmp = oracle.compare_f32(yr, yp)
    print(f"  f={freq:7.1f} Hz: L_ref={Lr:9.5f} L_prd={Lp:9.5f} dL={Lr-Lp:+.6f} dB | SNR={cmp['snr_db']:6.2f} dB max_abs={cmp['max_abs']:.3e}")

# 2. Check enable_sc_hp = 0 (param 10 = 0) at 1 kHz and 100 Hz to isolate sc1 vs sc2!
print("\n=== 2. ISOLATE SC1 (BS.1770 shelf) vs SC2 (80 Hz HPF): param 10 = 0 vs 1 ===")
for sc_hp in [0, 1]:
    for freq in [100.0, 1000.0, 4000.0]:
        x = array.array("f", [0.0] * (2 * n))
        for i in range(n):
            x[2 * i] = math.sin(2.0 * math.pi * freq * i / SR)
            x[2 * i + 1] = DC
        yr = oracle.run_box("Norm", x, 2, block_size=64, overrides=[("Norm", 10, float(sc_hp))])
        yp = Stage01Norm.from_introspect("Norm", enable_sc_hp=sc_hp).process_interleaved(x, 2, 64)
        i = 200 * 64 + 32
        ur = (yr[2*i+1]/DC + a1_200*(yr[2*(i-1)+1]/DC)) / (2.0 * b0_200)
        up = (yp[2*i+1]/DC + a1_200*(yp[2*(i-1)+1]/DC)) / (2.0 * b0_200)
        Lr = inv_curve(20.0 * math.log10(ur))
        Lp = inv_curve(20.0 * math.log10(up))
        print(f"  sc_hp={sc_hp} f={freq:6.1f} Hz: L_ref={Lr:9.5f} L_prd={Lp:9.5f} dL={Lr-Lp:+.6f} dB")

# 3. Check 1 kHz onset on blk 0..25 with exact single-impulse at sample 0, 1, 63, 64 (no sine ripple!)
print("\n=== 3. SINGLE IMPULSE AT SAMPLE k (amp=10.0) TO MEASURE EXACT p_fast POLE & SC IMPULSE ===")
n_imp = 2048
x = array.array("f", [0.0] * (2 * n_imp))
for i in range(n_imp):
    x[2 * i + 1] = DC
x[2 * 64] = 10.0 # impulse at sample 64 (start of chunk 1, after chunk_idx==1 reset!)
yr = oracle.run_box("Norm", x, 2, block_size=64)
yp = Stage01Norm.from_introspect("Norm").process_interleaved(x, 2, 64)
for blk in range(3, 12):
    i = blk * 64 + 32
    ur = (yr[2*i+1]/DC + a1_200*(yr[2*(i-1)+1]/DC)) / (2.0 * b0_200)
    up = (yp[2*i+1]/DC + a1_200*(yp[2*(i-1)+1]/DC)) / (2.0 * b0_200)
    Lr = inv_curve(20.0 * math.log10(ur))
    Lp = inv_curve(20.0 * math.log10(up))
    print(f"  imp@64 blk={blk:2d}: L_ref={Lr:9.5f} L_prd={Lp:9.5f} dL={Lr-Lp:+.6f} dB")
