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
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-8]
    if not gs: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

def make_segs512(segs):
    tot = sum(n for n, _ in segs)
    N = tot * 512
    x = array.array("f", [0.0]*(2*N))
    pos = 0
    for nb, amp in segs:
        for i in range(pos, pos + nb*512):
            if amp > 0:
                v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
                x[2*i] = v; x[2*i+1] = v
        pos += nb*512
    return x

a14 = 10.0**(-14.0/20.0)
a42 = 10.0**(-42.0/20.0)
a30 = 10.0**(-30.0/20.0)
a38 = 10.0**(-38.0/20.0)

# Sec 1: Inspect db = 0..15 of Tsil = 94 -> -42 dB (p28=-18) AND compare to stepped_pink b=94..115!
print("=== Sec 1: Tsil=94 silence -> 20 blks -42 dB (p28=-18) ===")
x = make_segs512([(94, 0.0), (20, a42)])
y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
for db in range(15):
    print(f"  b={94+db:3d} (db={db:2d}): L={get_L512(x, y, 94+db):.6f}")

# Sec 2: Inspect stepped_pink b=90..160 directly!
print("\n=== Sec 2: stepped_pink Oracle b=94..160 ===")
xp = array.array("f"); xp.frombytes((oracle.CAPTURES_DIR / "stepped_pink_v100_Poff" / "00_in.f32").read_bytes())
rp = array.array("f"); rp.frombytes((oracle.CAPTURES_DIR / "stepped_pink_v100_Poff" / "01_Norm.f32").read_bytes())
for b in list(range(94, 112)) + list(range(120, 165, 5)):
    L = get_L512(xp, rp, b)
    s0 = b*512; p512 = sum(xp[2*i]**2 + xp[2*i+1]**2 for i in range(s0, s0+512))/512.0
    Lb = 10.0*math.log10(max(p512, 1e-18))
    print(f"  b={b:3d}: L_ora={L if L is not None else -99:9.5f}  L_in={Lb:7.2f}")

# Sec 3: Inspect speech around b=400..445 (where -1.5 dB drop happened!)
print("\n=== Sec 3: speech Oracle b=400..440 ===")
xs = array.array("f"); xs.frombytes((oracle.CAPTURES_DIR / "speech_v100_Poff" / "00_in.f32").read_bytes())
rs = array.array("f"); rs.frombytes((oracle.CAPTURES_DIR / "speech_v100_Poff" / "01_Norm.f32").read_bytes())
for b in range(400, 440):
    L = get_L512(xs, rs, b)
    s0 = b*512; p512 = sum(xs[2*i]**2 + xs[2*i+1]**2 for i in range(s0, s0+512))/512.0
    Lb = 10.0*math.log10(max(p512, 1e-18))
    print(f"  b={b:3d}: L_ora={L if L is not None else -99:9.5f}  L_in={Lb:7.2f}")

# Sec 4: Inspect system_sounds around b=250..300 and b=560..670!
print("\n=== Sec 4: system_sounds Oracle b=255..295 and b=580..670 (step 5) ===")
xy = array.array("f"); xy.frombytes((oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "00_in.f32").read_bytes())
ry = array.array("f"); ry.frombytes((oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32").read_bytes())
for b in list(range(255, 295, 2)) + list(range(580, 675, 5)):
    L = get_L512(xy, ry, b)
    s0 = b*512; p512 = sum(xy[2*i]**2 + xy[2*i+1]**2 for i in range(s0, s0+512))/512.0
    Lb = 10.0*math.log10(max(p512, 1e-18))
    print(f"  b={b:3d}: L_ora={L if L is not None else -99:9.5f}  L_in={Lb:7.2f}")
