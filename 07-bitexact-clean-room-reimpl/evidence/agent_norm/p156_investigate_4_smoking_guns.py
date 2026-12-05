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
    lo, hi = -45.0, 15.0
    for _ in range(60):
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

# Test 1: Check UPPER BIN CLAMP of Branch 3 histogram!
# Feed 1 kHz sine at Lin = -6, -3, 0, +3, +6 dBFS (100 blks of 4k) with p28 = -18 -> check L_I at k=95 (with X-ray Lin+3)!
print("=== Test 1: Upper bin clamp of Branch 3 histogram ===")
for Lin in [-6.0, -3.0, 0.0, 2.0, 4.0, 6.0]:
    a = 10.0**(Lin/20.0)
    ax = 10.0**((Lin+3.0)/20.0)
    N = 101 * 4096
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        amp = ax if i >= 100*4096 else a
        v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    L99 = get_L512(x, y, 99*8 + 7)
    L100 = get_L512(x, y, 100*8 + 7)
    print(f"  Lin={Lin:+5.1f} dBFS (Lm={Lin-0.025:+6.3f}): L(k=99)={L99:+8.4f}  L(k=100,xray)={L100:+8.4f}")

# Test 2: Inspect music_synth b=836..852 and speech b=88..100 (mid-4k snaps!)
print("\n=== Test 2A: music_synth Oracle b=836..854 ===")
xm = array.array("f"); xm.frombytes((oracle.CAPTURES_DIR / "music_synth_v100_Poff" / "00_in.f32").read_bytes())
rm = array.array("f"); rm.frombytes((oracle.CAPTURES_DIR / "music_synth_v100_Poff" / "01_Norm.f32").read_bytes())
for b in range(836, 854):
    L = get_L512(xm, rm, b)
    s0 = b*512; p512 = sum(xm[2*i]**2 + xm[2*i+1]**2 for i in range(s0, s0+512))/512.0
    print(f"  b={b:3d} (b%8={b%8}): L_ora={L:9.5f}  L_in={10*math.log10(max(p512,1e-18)):7.2f}")

print("\n=== Test 2B: speech Oracle b=88..100 ===")
xs = array.array("f"); xs.frombytes((oracle.CAPTURES_DIR / "speech_v100_Poff" / "00_in.f32").read_bytes())
rs = array.array("f"); rs.frombytes((oracle.CAPTURES_DIR / "speech_v100_Poff" / "01_Norm.f32").read_bytes())
for b in range(88, 101):
    L = get_L512(xs, rs, b)
    s0 = b*512; p512 = sum(xs[2*i]**2 + xs[2*i+1]**2 for i in range(s0, s0+512))/512.0
    print(f"  b={b:3d} (b%8={b%8}): L_ora={L:9.5f}  L_in={10*math.log10(max(p512,1e-18)):7.2f}")

# Test 3: Inspect system_sounds b=136..186!
print("\n=== Test 3: system_sounds Oracle b=136..186 (step 2) ===")
xy = array.array("f"); xy.frombytes((oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "00_in.f32").read_bytes())
ry = array.array("f"); ry.frombytes((oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32").read_bytes())
for b in range(136, 188, 2):
    L = get_L512(xy, ry, b)
    s0 = b*512; p512 = sum(xy[2*i]**2 + xy[2*i+1]**2 for i in range(s0, s0+512))/512.0
    print(f"  b={b:3d} (b%8={b%8}): L_ora={L if L is not None else -99:9.5f}  L_in={10*math.log10(max(p512,1e-18)):7.2f}")
