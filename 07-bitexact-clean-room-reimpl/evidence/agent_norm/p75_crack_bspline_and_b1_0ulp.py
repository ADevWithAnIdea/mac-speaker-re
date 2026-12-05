import array, ctypes, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
DC = 1.0 / 65536.0
def f32(x): return struct.unpack("f", struct.pack("f", x))[0]
def f32_hex(x): return f"0x{struct.unpack('I', struct.pack('f', x))[0]:08x}"
def ulp(a, b):
    return abs(struct.unpack("i", struct.pack("f", a))[0] - struct.unpack("i", struct.pack("f", b))[0])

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
    h = 5.5; T = -12.0
    k0 = int(math.floor((L - T) / h))
    return sum(pwl_d(T + k*h) * bsp3_d((L - (T + k*h)) / h) for k in range(k0 - 1, k0 + 3))

# === 1. STATIC B-SPLINE FINE PROBE AROUND -29 dB (bs=512, n=512) ===
print("=== 1. STATIC B-SPLINE FINE PROBE AROUND -29 dB (bs=512) ===")
x_dc = array.array("f", [DC] * (2 * 512))
for L in [-30.0, -29.5, -29.25, -29.1, -29.0, -28.9, -28.75, -28.5, -28.0, -24.0, -18.0, -12.0, -6.0]:
    y_ref = oracle.run_box("Norm", x_dc, 2, block_size=512, overrides=[("Norm", 28, float(L))])
    y_prd = Stage01Norm.from_introspect("Norm", exp_reset_lkfs=float(L)).process_interleaved(x_dc, 2, 512)
    cmp = oracle.compare_f32(y_ref, y_prd)
    # Extract exact g from sample 511 (settled) AND sample 144 (first output sample)
    g144_r = f32(y_ref[2*144] * 65536.0)
    g511_r = f32(y_ref[2*511] * 65536.0)
    g511_p = f32(y_prd[2*511] * 65536.0)
    db_r = 20.0 * math.log10(g511_r)
    db_d = eval_d(L)
    print(f"  L={L:6.2f}: ref_db={db_r:11.7f} err_db={db_r-db_d:+.7f} | ulp_all={cmp['max_ulp']:2d} | g144={f32_hex(g144_r)} g511_r={f32_hex(g511_r)} g511_p={f32_hex(g511_p)}")

# === 2. BRANCH 1: EXACT BLOCK-BY-BLOCK ON 1 kHz 0 dBFS ONSET (bs=64, 256, 512) ===
print("\n=== 2. BRANCH 1 RESIDUAL (12-19 ULP) ON 1 kHz 0 dBFS ONSET (bs=64, blk=3..18) ===")
n = 2048
x = array.array("f", [0.0] * (2 * n))
for i in range(n):
    x[2 * i] = math.sin(2.0 * math.pi * 1000.0 * i / SR)
    x[2 * i + 1] = DC
yr = oracle.run_box("Norm", x, 2, block_size=64)
yp = Stage01Norm.from_introspect("Norm").process_interleaved(x, 2, 64)
k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = f32(k200 / (1.0 + k200))
a1_200 = f32((k200 - 1.0) / (1.0 + k200))

def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

for blk in range(4, 20):
    i = blk * 64 + 32
    ur = (yr[2*i+1]/DC + a1_200*(yr[2*(i-1)+1]/DC)) / (2.0 * b0_200)
    up = (yp[2*i+1]/DC + a1_200*(yp[2*(i-1)+1]/DC)) / (2.0 * b0_200)
    Lr = inv_curve(20.0 * math.log10(ur))
    Lp = inv_curve(20.0 * math.log10(up))
    print(f"  blk={blk:2d}: L_ref={Lr:10.6f} L_prd={Lp:10.6f} dL={Lr-Lp:+.6f} dB | u_ulp={ulp(f32(ur), f32(up)):2d}")

# === 3. SINGLE IMPULSE AT SAMPLE 64 WITH sc_hp=0 vs sc_hp=1 TO ISOLATE SC1 vs SC2 vs p_fast ===
print("\n=== 3. IMPULSE AT SAMPLE 64 (amp=10.0, sc_hp=0 vs 1, bs=64) ===")
x_imp = array.array("f", [0.0] * (2 * 1024))
for i in range(1024): x_imp[2*i+1] = DC
x_imp[2*64] = 10.0
for sc_hp in [0, 1]:
    yr = oracle.run_box("Norm", x_imp, 2, block_size=64, overrides=[("Norm", 10, float(sc_hp))])
    yp = Stage01Norm.from_introspect("Norm", enable_sc_hp=sc_hp).process_interleaved(x_imp, 2, 64)
    i = 5 * 64 + 32
    ur = (yr[2*i+1]/DC + a1_200*(yr[2*(i-1)+1]/DC)) / (2.0 * b0_200)
    up = (yp[2*i+1]/DC + a1_200*(yp[2*(i-1)+1]/DC)) / (2.0 * b0_200)
    Lr = inv_curve(20.0 * math.log10(ur))
    Lp = inv_curve(20.0 * math.log10(up))
    cmp = oracle.compare_f32(yr, yp)
    print(f"  sc_hp={sc_hp}: L_ref={Lr:10.6f} L_prd={Lp:10.6f} dL={Lr-Lp:+.6f} dB | max_ulp={cmp['max_ulp']:3d} SNR={cmp['snr_db']:.2f} dB")
