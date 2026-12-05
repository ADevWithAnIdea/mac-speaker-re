import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]

# 1. Check why p93 Part 1 had ulp=3..10 while probe10_norm.py had 0 ULP!
DC = 1.0 / 65536.0
x_dc = array.array("f", [DC]*(2*512))
print("=== 1. ORACLE vs OUR C KERNEL ON STATIC B-SPLINE ===")
for L in [-30.0, -29.001, -29.0, -28.999, -23.5, -18.0, -12.0, -6.5, 0.0]:
    y_o = oracle.run_box("Norm", x_dc, 2, block_size=512, overrides=[("Norm", 28, L)])
    st = Stage01Norm(sample_rate=SR, exp_reset_lkfs=L)
    y_m = st.process_interleaved(x_dc, block_size=512)
    cmp = oracle.compare_f32(y_o, y_m)
    print(f"  L={L:8.3f}: max_ulp={cmp['max_ulp']:2d}  y_o[511]=0x{f2u(y_o[2*511]):08x}  y_m[511]=0x{f2u(y_m[2*511]):08x}")

# 2. Compare Oracle at bs=64, 128, 256, 512 on exact same signal: 0 dBFS (5120 samps) -> -24 dBFS
N = SR * 4
a0 = 1.0
a24 = 10.0**(-24.0/20.0)
x = array.array("f", [0.0]*(2*N))
for i in range(N):
    amp = a0 if i < 5120 else a24
    v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
    x[2*i] = v; x[2*i+1] = v

print("\n=== 2. COMPARE ORACLE AT bs=64, 128, 256, 512 ON 0 dBFS (5120) -> -24 dBFS ===")
ys = {}
for bs in [64, 128, 256, 512]:
    ys[bs] = oracle.run_box("Norm", x, 2, block_size=bs, overrides=[("Norm", 28, -28.0)])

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

k200 = math.tan(math.pi * 200.0 / SR)
b0 = f32(k200 / (1.0 + k200))
a1 = f32((k200 - 1.0) / (1.0 + k200))
def get_L_at(y, sample_end):
    us = []
    for i in range(sample_end - 40, sample_end):
        x0 = x[2*(i-144)]; x1 = x[2*(i-1-144)]
        if abs(x0) > 1e-4 and abs(x1) > 1e-4:
            g0 = y[2*i]/x0; g1 = y[2*(i-1)]/x1
            us.append((g0 + a1*g1)/(2.0*b0))
    us.sort()
    return inv_curve(20.0*math.log10(us[len(us)//2]))

st512 = Stage01Norm(sample_rate=SR, exp_reset_lkfs=-28.0)
ym512 = st512.process_interleaved(x, block_size=512)
st64 = Stage01Norm(sample_rate=SR, exp_reset_lkfs=-28.0)
ym64 = st64.process_interleaved(x, block_size=64)

for b in [20, 60, 100, 140, 180, 220, 260, 300, 340]:
    s_end = (b + 1) * 512
    L64  = get_L_at(ys[64],  s_end)
    L128 = get_L_at(ys[128], s_end)
    L256 = get_L_at(ys[256], s_end)
    L512 = get_L_at(ys[512], s_end)
    Lm512 = get_L_at(ym512, s_end)
    print(f"  b={b:3d} (t={s_end/SR:5.3f}s): bs64={L64:9.5f} bs128={L128:9.5f} bs256={L256:9.5f} bs512={L512:9.5f} | our512={Lm512:9.5f} err={Lm512-L512:+.5f}")

print("  SNR our vs Oracle (bs=512):", oracle.compare_f32(ys[512], ym512)["snr_db"])
print("  SNR our vs Oracle (bs=64): ", oracle.compare_f32(ys[64], ym64)["snr_db"])
