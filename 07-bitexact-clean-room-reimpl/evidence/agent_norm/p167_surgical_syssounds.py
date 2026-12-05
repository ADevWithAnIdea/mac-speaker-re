import array, math, sys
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
    s0 = b * 512 + 256; s1 = (b + 1) * 512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-6]
    if not gs: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

x_sys = array.array("f"); x_sys.frombytes((oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "00_in.f32").read_bytes())

# Test 1: X-ray L_I at k=22 (b=176) on system_sounds! Wait: at b=176, L_d1 = -22.633!
# So we can't see L_I below -22.633 unless we let L_d1 decay first!
# Append 40 blks of -42 dB after b=176 -> L_d1 decays fast to -35 dB, exposing L_d3!
# Even better: append 16 blks of -60 dB? No, -42 dB lets L_d1 drop below -25 within 15 blks (before delay_512=26 enters boxcar!)
print("=== Test 1: Expose exact L_d3 at k=18, 19, 20, 21, 22, 23, 24 on system_sounds! ===")
a42 = 10.0**(-42.0/20.0)
for b_cut in [145, 153, 161, 169, 175, 177, 185]:
    # Append 20 blks of -42 dB so B1 drops below -26 (and < delay_512=26 so doesn't enter boxcar!)
    # Wait: if we append -42 dB right after silence (b_cut=161,169), it might trigger -1.5 dB!
    # So check b_cut=175 (BEFORE k=22) and b_cut=177 (AFTER k=22), after -1.5 dB ALREADY fired at b=170!
    x = array.array("f", x_sys[:2 * b_cut * 512])
    for i in range(b_cut * 512, (b_cut + 20) * 512):
        v = math.sin(2.0*math.pi*1000.0*i/SR) * a42
        x.append(v); x.append(v)
    y = oracle.run_box("Norm", x, 2, block_size=512)
    vals = [get_L512(x, y, b_cut + db) for db in [0, 2, 4, 8, 12, 16, 19]]
    print(f"  b_cut={b_cut:3d} (k={b_cut/8:5.2f}): +[0,2,4,8,12,16,19] = " + " ".join(f"{v:7.3f}" if v else "   None" for v in vals))

# Test 2: Zero out b=144..167? Or zero out b=100..167? Check b=175, 176, 177!
print("\n=== Test 2: Surgical zeroing on system_sounds[:186*512] to see what caused drop at b=176 ===")
for label, z0, z1 in [("original", 0, 0), ("zero b=136..167", 136, 167), ("zero b=120..167", 120, 167),
                      ("zero b=100..167", 100, 167), ("zero b=80..167", 80, 167), ("zero b=60..167", 60, 167)]:
    x = array.array("f", x_sys[:2 * 186 * 512])
    for b in range(z0, z1):
        for i in range(b*512, (b+1)*512):
            x[2*i] = 0.0; x[2*i+1] = 0.0
    y = oracle.run_box("Norm", x, 2, block_size=512)
    vals = [get_L512(x, y, b) for b in [169, 170, 175, 176, 180, 185]]
    print(f"  {label:18s}: [169,170,175,176,180,185] = " + " ".join(f"{v:7.3f}" if v else "   None" for v in vals))

# Test 3: Also check VAD mode on system_sounds[:320*512]!
print("\n=== Test 3: Compare DEFAULT vs VAD (p45=1.0) on system_sounds b=112..320 ===")
x3 = x_sys[:2 * 320 * 512]
yd = oracle.run_box("Norm", x3, 2, block_size=512)
yv = oracle.run_box("Norm", x3, 2, block_size=512, overrides=[("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 1.0)])
for b in [144, 170, 175, 176, 184, 282, 285, 288, 296, 304, 312]:
    Ld = get_L512(x3, yd, b); Lv = get_L512(x3, yv, b)
    print(f"  b={b:3d} (k={b/8:5.2f}): Ld={Ld:8.4f}  Lv={Lv:8.4f}")
