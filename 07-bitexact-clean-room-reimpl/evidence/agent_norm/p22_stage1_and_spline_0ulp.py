import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
DC_PROBE = 1.0 / 65536.0
k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = struct.unpack("f", struct.pack("f", k200 / (1.0 + k200)))[0]
a1_200 = struct.unpack("f", struct.pack("f", (k200 - 1.0) / (1.0 + k200)))[0]

def f32(x): return struct.unpack("f", struct.pack("f", x))[0]
def fhex(x): return hex(struct.unpack("<I", struct.pack("<f", x))[0])

def bspline3(u):
    a = abs(u)
    if a < 1.0: return (2.0 / 3.0) - a * a + 0.5 * a * a * a
    elif a < 2.0: t = 2.0 - a; return (t * t * t) / 6.0
    return 0.0

def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    elif L <= T: return -(M / (M + U)) * (L - T)
    else: return -((abs(T) - D) / abs(T)) * (L - T)

def eval_curve(L):
    k0 = math.floor((L + 12.0) / 5.5)
    return sum(pwl_gain(-12.0 + k * 5.5) * bspline3((L - (-12.0 + k * 5.5)) / 5.5) for k in range(k0 - 1, k0 + 3))

def inv_curve(gdb):
    lo, hi = -45.0, 20.0
    if gdb >= 8.0 - 1e-12: return -45.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if eval_curve(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

# 1. Check BS.1770 Stage 1 exact frequency response against Oracle at 100, 500, 1000, 2000, 4000, 8000, 12000, 16000 Hz!
# Use Branch 1 at t=0.45s (15 tau -> exact steady state!) with sc_hp=0
print("=== 1. BS.1770 STAGE 1 EXACT RESPONSE (sc_hp=0, 0.45s, bs=64) ===")
# Compare:
#   (A) ITU-R BS.1770-4 Table 1 48 kHz coeffs
#   (B) Analytical bilinear from f0=1681.974450955533, G=3.999843853973347, Q=0.7071752369554196
#   (C) Analytical bilinear from f0=1682, G=4.0, Q=1/sqrt(2)
#   (D) Analytical bilinear from f0=1500, G=4.0, Q=1/sqrt(2)
def bs1770_stage1_design(f0, G_db, Q, sr=48000.0):
    Vh = 10.0 ** (G_db / 20.0)
    Vb = Vh ** 0.4996667741545416
    K = math.tan(math.pi * f0 / sr)
    a0 = 1.0 + K / Q + K * K
    b0 = (Vh + Vb * K / Q + K * K) / a0
    b1 = 2.0 * (K * K - Vh) / a0
    b2 = (Vh - Vb * K / Q + K * K) / a0
    a1 = 2.0 * (K * K - 1.0) / a0
    a2 = (1.0 - K / Q + K * K) / a0
    return b0, b1, b2, a1, a2

# Wait: what about standard RBJ high-shelf (Vb = sqrt(Vh))?
def rbj_hishelf(f0, G_db, Q, sr=48000.0):
    A = 10.0 ** (G_db / 40.0)
    w0 = 2.0 * math.pi * f0 / sr
    cw = math.cos(w0); sw = math.sin(w0)
    alpha = sw / (2.0 * Q)
    a0 = (A + 1) - (A - 1)*cw + 2*math.sqrt(A)*alpha
    b0 = A*((A + 1) + (A - 1)*cw + 2*math.sqrt(A)*alpha) / a0
    b1 = -2*A*((A - 1) + (A + 1)*cw) / a0
    b2 = A*((A + 1) + (A - 1)*cw - 2*math.sqrt(A)*alpha) / a0
    a1 = 2*((A - 1) - (A + 1)*cw) / a0
    a2 = ((A + 1) - (A - 1)*cw - 2*math.sqrt(A)*alpha) / a0
    return b0, b1, b2, a1, a2

cands = {
    "ITU_tab": (1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585),
    "ITU_ana": bs1770_stage1_design(1681.974450955533, 3.999843853973347, 0.7071752369554196),
    "RBJ_1682": rbj_hishelf(1681.974450955533, 3.999843853973347, 0.7071752369554196),
    "RBJ_4dB": rbj_hishelf(1682.0, 4.0, 1.0/math.sqrt(2.0)),
}
# Wait: also check if Stage 2 RLB HPF has gain != 1.0 at Nyquist!!
# Look at RLB: b=[1,-2,1], a=[1, -1.99004745483398, 0.99007225036621] -> at Nyquist (z=-1):
# H2(-1) = 4 / (1 + 1.99004745 + 0.99007225) = 4 / 3.9801197 = 1.004995 (+0.04328 dB)!
# Wait: what if Oracle normalized Stage 2 RLB HPF to 0 dB at Nyquist (b0 = norm instead of 1.0)?!
# NO! Earlier we measured sc_hp=1 vs sc_hp=0 at 12000 Hz: L1 - L0 = -0.043184 dB, which matched un-normalized RLB to 0.00004 dB!

# Wait: WHY was L_ref - 10log10(p) = -8.0017 dB at 12 kHz, -7.9988 at 8 kHz, -7.9986 at 16 kHz?!
# CHECK 12 kHz = fs/4 EXACTLY! sin(2*pi*12000*i/48000) = 0, 1, 0, -1, so w[i]^2 has ZERO ripple at 24 kHz,
# Wait: at 12 kHz, w[i] = A * cos(pi*i/2 + phi) -> w[i]^2 = A^2 * (0.5 + 0.5*cos(pi*i + 2*phi))!
# If phi != pi/4, then w[i]^2 STILL alternates between A^2*cos^2(phi) and A^2*sin^2(phi) EVERY SAMPLE!!
# At i % 64 == 0 (EVEN i!), we ALWAYS sample the SAME parity (EVEN i!!), which is LOWER than the mean 0.5 if cos^2(phi) < 0.5!!
# OH!! HAHAHAHA!! Let's verify THAT!
n = 21600
x = array.array("f", [0.0] * (2 * n))
for i in range(n):
    x[2 * i] = math.sin(2.0 * math.pi * 12000.0 * i / SR)
    x[2 * i + 1] = DC_PROBE
ref = oracle.run_box("Norm", x, 2, block_size=64, overrides=[("Norm", 6, 0.0), ("Norm", 10, 0.0), ("Norm", 28, -30.0)])
b_last = (n // 64) - 1
i0 = b_last * 64
g1 = ref[2 * (i0 + 63) + 1] / DC_PROBE
g2 = ref[2 * (i0 + 62) + 1] / DC_PROBE
u_ref = (g1 + a1_200 * g2) / (2.0 * b0_200)
L_ref = inv_curve(20.0 * math.log10(u_ref))

# Compare exact sample-by-sample simulation of ITU_tab at i = b_last * 64!
b1_0, b1_1, b1_2, a1_1, a1_2 = cands["ITU_tab"]
b2_0, b2_1, b2_2, a2_1, a2_2 = 1.0, -2.0, 1.0, -1.99004745483398, 0.99007225036621
z1_1 = z1_2 = z2_1 = z2_2 = 0.0
a_pf = math.exp(-1.0 / (SR * 0.030))
pf = 0.0
for i in range(b_last * 64 + 1):
    if i == 64: z1_1 = z1_2 = z2_1 = z2_2 = 0.0
    xi = x[2 * i]
    t = b1_0 * xi + z1_1; z1_1 = b1_1 * xi - a1_1 * t + z1_2; z1_2 = b1_2 * xi - a1_2 * t
    w = b2_0 * t + z2_1; z2_1 = b2_1 * t - a2_1 * w + z2_2; z2_2 = b2_2 * t - a2_2 * w
    pf = a_pf * pf + (1.0 - a_pf) * (w * w)
L_sim = 10.0 * math.log10(pf) - 8.0
print(f"  12 kHz exact even-sample parity check: L_ref={L_ref:.7f}  L_sim={L_sim:.7f}  diff={L_ref - L_sim:+.7f} dB")

# 2. Check why static B-spline had -2 ULP at L=-20.5 (gdb=4.0 dB) and L=-6.0 (gdb=-1.0 dB)!
# Wait: what if the static curve evaluates in FLOAT32 or uses a LUT with linear interpolation?!
print("\n=== 2. STATIC B-SPLINE LUT / FLOAT32 TEST (L = -29.0 .. -28.0 in 0.1 dB steps) ===")
x_dc = array.array("f", [DC_PROBE] * 32)
for k in range(-295, -279):
    L = k * 0.1
    ref0 = oracle.run_box("Norm", x_dc, 2, block_size=1, overrides=[("Norm", 6, 0.0), ("Norm", 28, L)])
    g0 = ref0[0] / DC_PROBE
    gdb_ref = 20.0 * math.log10(g0)
    gdb_ex = eval_curve(L)
    print(f"  L={L:6.2f}: gdb_ref={gdb_ref:11.7f}  exact={gdb_ex:11.7f}  diff={gdb_ref - gdb_ex:+.7f} dB")
