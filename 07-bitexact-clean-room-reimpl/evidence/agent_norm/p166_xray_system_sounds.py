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

# X-ray Oracle's EXACT L_I at k = 14..36 of system_sounds!
# To read L_I at block b = k*8 + 1 without triggering B1 (-17 -> -24.3 < -21!), append 6 blks of -16 dB tone!
# Wait: -16 dB has L_fast = -15.33 -> L_fast - 2.0 = -17.33 > -20 -> unlocks L_I! And B1 = -23.33, B2 = -20.33 (only 6 blks < 48)!
a16 = 10.0**(-16.0/20.0)
print("=== X-RAYING ORACLE'S EXACT HIDDEN L_I(k) ON system_sounds k=14..36 ===")
print("   k   b   |  L_I_ora (xray)  dL_I   |  L_raw(k) (no xray, b+0)")
# Also run raw system_sounds once
y_raw = oracle.run_box("Norm", x_sys[:2*300*512], 2, block_size=512)
prev = None
for k in range(14, 37):
    b_cut = k * 8 + 1
    x_test = array.array("f", x_sys[:2 * b_cut * 512])
    # Append 6 blocks of -16 dB 1 kHz tone (use -15 dB so L_fast - 2 = -16.33 > -20, B1 = -22.33)
    # Wait: if L_d1 is > -22 (e.g. k=24..31 where B1 is -16.2!), use -14 dB? No, B1 is already at -16.2!
    # Wait: at k=24..31, B1 is -16.2..-20.4, so we can't see L_I below B1! That's fine, we can see k=14..23 AND k=34..36!
    # Actually at k=24..31 we can't hide B1, BUT at k=14..23 AND k=35..36 B1 is < -22!
    for i in range(b_cut * 512, (b_cut + 6) * 512):
        v = math.sin(2.0*math.pi*1000.0*i/SR) * a16
        x_test.append(v); x_test.append(v)
    y_test = oracle.run_box("Norm", x_test, 2, block_size=512)
    L_xr = get_L512(x_test, y_test, b_cut + 5)
    L_raw = get_L512(x_sys, y_raw, k * 8)
    dL = (L_xr - prev) if prev is not None else 0.0
    lr_s = f"{L_raw:8.4f}" if L_raw is not None else "    None"
    print(f"  {k:2d}  {k*8:3d}  |   {L_xr:9.5f}   {dL:+7.4f}  |  {lr_s}")
    prev = L_xr
