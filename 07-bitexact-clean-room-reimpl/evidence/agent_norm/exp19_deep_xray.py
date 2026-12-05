import sys, math, struct, array, ctypes
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp

SR = 48000
dc = 1.0 / 65536.0

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def f2h(x): return hex(f2u(x))

def bspline3(u):
    a = abs(u)
    if a < 1.0: return (2.0/3.0) - a*a + 0.5*a*a*a
    elif a < 2.0: t = 2.0 - a; return t*t*t / 6.0
    return 0.0

def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    elif L <= T: return -(M / (M + U)) * (L - T)
    else: return -((abs(T) - D) / abs(T)) * (L - T)

def eval_bspline_curve(L, h=5.5, T=-12.0, M=8.0, U=9.0, D=10.0):
    k0 = math.floor((L - T) / h)
    return sum(pwl_gain(T + k * h, T, M, U, D) * bspline3((L - (T + k * h)) / h) for k in range(k0 - 1, k0 + 3))

def inv_bspline(gdb):
    lo, hi = -60.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if eval_bspline_curve(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

# === 1. Verify 3-tier TDF-II 200 Hz LPF at 0 ULP using libstage10a.dylib! ===
print("=== 1. Verify 3-tier TDF-II 200 Hz LPF against oracle across bs=1, 4, 8, 16, 512 ===")
lib10 = ctypes.CDLL("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/libstage10a.dylib")
class LsmBiquad(ctypes.Structure):
    _fields_ = [
        ("b0", ctypes.c_float), ("b1", ctypes.c_float), ("b2", ctypes.c_float),
        ("a1", ctypes.c_float), ("a2", ctypes.c_float),
        ("H", ctypes.c_float * 8), ("C1", ctypes.c_float * 8), ("C2", ctypes.c_float * 8),
        ("z1", ctypes.c_float), ("z2", ctypes.c_float),
    ]
lib10.lsm_biquad_init.argtypes = [ctypes.POINTER(LsmBiquad)] + [ctypes.c_float]*5
lib10.lsm_biquad_process_block.argtypes = [ctypes.POINTER(LsmBiquad), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

k = math.tan(math.pi * 200.0 / SR)
b0 = mp.f32(k / (1.0 + k))
a1 = mp.f32((k - 1.0) / (1.0 + k))

g8 = mp.f32(10.0 ** (8.0 / 20.0))
for bs in [1, 4, 8, 16, 512]:
    bq = LsmBiquad()
    lib10.lsm_biquad_init(ctypes.byref(bq), b0, b0, 0.0, a1, 0.0)
    bq.z1 = mp.f32(g8 * (1.0 - b0))
    bq.z2 = 0.0
    xin = (ctypes.c_float * bs)(*([g8] * bs))
    yout = (ctypes.c_float * bs)()
    for _ in range(512 // bs):
        lib10.lsm_biquad_process_block(ctypes.byref(bq), xin, yout, bs)
    y_ora = oracle.run_box("Norm", array.array("f", [dc]) * (2 * 512), block_size=bs, overrides=[("Norm", 28, -40.0)])
    g_ora = y_ora[2*511] / dc
    print(f"  bs={bs:3d}: pred={yout[bs-1]:.9f} ({f2h(yout[bs-1])}) | ora={g_ora:.9f} ({f2h(g_ora)}) | diff_ulp={f2u(yout[bs-1]) - f2u(g_ora)}")

# Test step on block 4 of bs=512!
x = array.array("f", [0.0]) * (2 * 4096)
for i in range(4096):
    x[2*i] = 0.5 * math.sin(2.0 * math.pi * 1000.0 * i / SR) if i >= 512 else 0.0
    x[2*i+1] = dc
y_step = oracle.run_box("Norm", x, block_size=512)
g_step = [y_step[2*i+1] / dc for i in range(4096)]
# Wait: steady state of block 4 is g_step[2559] = 1.356545448 (with 8-wide DC gain!), so target u = g_step[2559] / dc_gain_8wide
g_init_u = mp.f32(10.0 ** (eval_bspline_curve(-18.0) / 20.0))
bq = LsmBiquad()
lib10.lsm_biquad_init(ctypes.byref(bq), b0, b0, 0.0, a1, 0.0)
bq.z1 = mp.f32(g_init_u * (1.0 - b0))
bq.z2 = 0.0
# Run 4 blocks of constant g_init_u
xin = (ctypes.c_float * 512)(*([g_init_u] * 512))
yout = (ctypes.c_float * 512)()
for _ in range(4):
    lib10.lsm_biquad_process_block(ctypes.byref(bq), xin, yout, 512)
print(f"  step pre-block4: pred={yout[511]:.9f} ({f2h(yout[511])}) vs ora={g_step[2047]:.9f} ({f2h(g_step[2047])})")
# Now search u4 in +-5 ULP around g_step[2559] / 0.9999995 to see if ALL 512 samples of block 4 match to 0 ULP!
u4_approx = f2u(g_step[2559])
best = (999999, 0, 0)
for du in range(-10, 11):
    u4 = struct.unpack("<f", struct.pack("<I", u4_approx + du))[0]
    bq2 = LsmBiquad()
    ctypes.memmove(ctypes.byref(bq2), ctypes.byref(bq), ctypes.sizeof(LsmBiquad))
    x4 = (ctypes.c_float * 512)(*([u4] * 512))
    y4 = (ctypes.c_float * 512)()
    lib10.lsm_biquad_process_block(ctypes.byref(bq2), x4, y4, 512)
    diffs = sum(1 for i in range(512) if f2u(y4[i]) != f2u(g_step[2048 + i]))
    max_u = max(abs(f2u(y4[i]) - f2u(g_step[2048 + i])) for i in range(512))
    if (diffs, max_u) < (best[0], best[1]):
        best = (diffs, max_u, u4)
print(f"  block 4 step (512 samples): best diffs={best[0]}/512, max_ulp={best[1]}, u4={best[2]:.9f} ({f2h(best[2])})")

# === 2. Detector 1 release rate vs amplitude (12 kHz, 100ms pulse, exp=-60, bs=512) ===
print("\n=== 2. Detector 1 release rate vs amplitude (12 kHz, 100ms pulse, exp=-60) ===")
n_3s = 512 * 240
for amp in [2.0, 1.0, 0.5, 0.25, 0.125]:
    x2 = array.array("f", [0.0]) * (2 * n_3s)
    for i in range(4800): x2[2*i] = amp * math.sin(2*math.pi*12000*i/SR)
    for i in range(n_3s): x2[2*i+1] = dc
    y2 = oracle.run_box("Norm", x2, block_size=512, overrides=[("Norm", 28, -60.0)])
    L_pk = inv_bspline(20.0 * math.log10(y2[2*(10*512+511)+1] / dc))
    L110 = inv_bspline(20.0 * math.log10(y2[2*(110*512+511)+1] / dc))
    L109 = inv_bspline(20.0 * math.log10(y2[2*(109*512+511)+1] / dc))
    L200 = inv_bspline(20.0 * math.log10(y2[2*(200*512+511)+1] / dc))
    L199 = inv_bspline(20.0 * math.log10(y2[2*(199*512+511)+1] / dc))
    d110 = L110 - L109; d200 = L200 - L199
    print(f"  amp={amp:5.3f}: L_pk={L_pk:+8.4f} | b110: L={L110:+8.4f} dL={d110:+.6f} | b200: L={L200:+8.4f} dL={d200:+.6f}")

# === 3. Detector 3 step-down trace (4s @ 0 dBFS, then 4s @ -12 dBFS): print EVERY block where L changes! ===
print("\n=== 3. Detector 3 step-down (4s @ 0 dBFS -> 4s @ -12 dBFS): every change block ===")
n_8s = 512 * 750
a12 = 10.0 ** (-12.0 / 20.0)
x3 = array.array("f", [0.0]) * (2 * n_8s)
for i in range(n_8s):
    a = 1.0 if i < 375 * 512 else a12
    x3[2*i] = a * math.sin(2*math.pi*1000*i/SR)
    x3[2*i+1] = dc
y3 = oracle.run_box("Norm", x3, block_size=512)
prev_L = inv_bspline(20.0 * math.log10(y3[2*(374*512+511)+1] / dc))
chg = []
for b in range(375, 750):
    L = inv_bspline(20.0 * math.log10(y3[2*(b*512+511)+1] / dc))
    if abs(L - prev_L) > 1e-5:
        chg.append((b, b - 375, L, L - prev_L))
        prev_L = L
print(f"  Total change blocks in [375..749]: {len(chg)}")
for b, rb, L, dL in chg[:25]:
    print(f"    b={b:3d} (rel={rb:3d}, mod8={b%8}, dt={(rb+1)*512/SR*1000:7.1f}ms): L={L:+9.5f} dL={dL:+.6f}")
