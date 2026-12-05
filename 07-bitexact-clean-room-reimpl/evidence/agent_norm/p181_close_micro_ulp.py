import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
def f32_ulp(a, b):
    ia = struct.unpack("<i", struct.pack("<f", float(a)))[0]
    ib = struct.unpack("<i", struct.pack("<f", float(b)))[0]
    if ia < 0: ia = 0x80000000 - ia
    if ib < 0: ib = 0x80000000 - ib
    return ia - ib

def eval_d(L, T=-12.0, M=8.0, U=9.0, D=10.0, h=5.5):
    def pwl(z):
        if z <= T - (M + U): return M
        if z <= T: return (-M / (M + U)) * (z - T)
        return (-(abs(T) - D) / abs(T)) * (z - T)
    u = (L - T) / h; k = int(math.floor(u)); t = u - k
    w0 = ((1.0 - t)**3)/6.0; w1 = (3*t**3 - 6*t**2 + 4)/6.0
    w2 = (-3*t**3 + 3*t**2 + 3*t + 1)/6.0; w3 = (t**3)/6.0
    return w0*pwl(T+h*(k-1)) + w1*pwl(T+h*k) + w2*pwl(T+h*(k+1)) + w3*pwl(T+h*(k+2))

# Sec 1: Fine sweep around -29.0 and -12.0 with DC_PROBE = 1/65536 (exact power of 2)!
DC = 1.0 / 65536.0
x_dc = array.array("f", [DC]*(2*512))
print("=== Sec 1: Static B-spline ULP error around -29.0 and -12.0 ===")
for L in [-30.0, -29.5, -29.2, -29.1, -29.05, -29.0, -28.95, -28.9, -28.8, -28.5, -28.0,
          -13.0, -12.5, -12.2, -12.1, -12.05, -12.01, -12.0, -11.99, -11.95, -11.9, -11.8, -11.5, -11.0]:
    y = oracle.run_box("Norm", x_dc, 2, block_size=512, overrides=[("Norm", 28, L)])
    g_ora = y[2*400] / DC
    g_bs  = float(struct.unpack("<f", struct.pack("<f", 10.0**(eval_d(L)/20.0)))[0])
    ulp = f32_ulp(g_ora, g_bs)
    gdb_ora = 20.0*math.log10(g_ora)
    gdb_bs  = eval_d(L)
    print(f"  L={L:7.2f}: ora_db={gdb_ora:10.7f}  bs_db={gdb_bs:10.7f}  diff_db={gdb_ora-gdb_bs:+.7f}  ulp={ulp:+4d}")

# Sec 2: Branch 1 1 kHz 0 dBFS onset (bs=512): inspect EXACT per-block error in dB and ULP!
print("\n=== Sec 2: Branch 1 1 kHz 0 dBFS onset (bs=512) block-by-block residual ===")
N = 40 * 512
x1 = array.array("f", [0.0]*(2*N))
for i in range(N):
    v = math.sin(2.0*math.pi*1000.0*i/SR)
    x1[2*i] = v; x1[2*i+1] = v
yo1 = oracle.run_box("Norm", x1, 2, block_size=512)
st = Stage01Norm(sample_rate=SR)
ys1 = st.process(x1, block_size=512)
for b in range(0, 20):
    i = b*512 + 400
    g_o = yo1[2*i] / x1[2*(i-144)] if i >= 144 and abs(x1[2*(i-144)]) > 0.1 else 0.0
    g_s = ys1[2*i] / x1[2*(i-144)] if i >= 144 and abs(x1[2*(i-144)]) > 0.1 else 0.0
    if g_o > 0 and g_s > 0:
        print(f"  b={b:2d}: g_ora={g_o:.8f}  g_sim={g_s:.8f}  ulp={f32_ulp(g_o,g_s):+4d}  dB_err={20*math.log10(g_s/g_o):+.7f}")
