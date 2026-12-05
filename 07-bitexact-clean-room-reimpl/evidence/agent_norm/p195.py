import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
DC = 1.0 / 65536.0

print("=== 1. ULTRA-FINE B-SPLINE SCAN AROUND -29.0 AND -11.5 ===")
x_dc = array.array("f", [DC] * (2 * 512))
for base in (-29.0, -11.5):
    print(f"--- Around {base} dB ---")
    for k in range(-10, 11):
        L = round(base + 0.05 * k, 4)
        ref = oracle.run_box("Norm", x_dc, 2, block_size=512, overrides=[("Norm", 28, float(L))])
        pred = Stage01Norm.from_introspect("Norm", exp_reset_lkfs=float(L)).process_interleaved(x_dc, 2, 512)
        res = oracle.compare_f32(ref, pred)
        gr = ref[2*511] / DC; gp = pred[2*511] / DC
        err_db = 20.0 * math.log10(gp / gr)
        if res["max_ulp"] > 0 or abs(k) <= 4:
            print(f"  L={L:7.3f}: ulp={res['max_ulp']:2d} err_db={err_db:+.8f} g_ora={gr:.8f} g_prd={gp:.8f}")

print("\n=== 2. MULTI-FREQ 0 dBFS ONSET RESIDUALS (80, 250, 1k, 4k, 10k Hz, bs=512) ===")
n = 4096
for freq in (80.0, 250.0, 1000.0, 4000.0, 10000.0):
    x = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        x[2*i] = math.sin(2.0 * math.pi * freq * i / SR)
        x[2*i+1] = DC
    ref = oracle.run_box("Norm", x, 2, block_size=512)
    pred = Stage01Norm.from_introspect("Norm").process_interleaved(x, 2, 512)
    res = oracle.compare_f32(ref, pred)
    # Also check block-by-block gain ratio err_db at b=1..7
    berrs = []
    for b in range(1, 8):
        i = b*512 + 511
        gr = ref[2*i+1] / DC; gp = pred[2*i+1] / DC
        berrs.append(20.0 * math.log10(gp / gr))
    print(f"  f={freq:7.1f} Hz: SNR={res['snr_db']:6.2f} dB max_ulp={res['max_ulp']:3d} max_abs={res['max_abs']:.2e} | b1..7 dG(1e-6 dB)={[round(v*1e6,1) for v in berrs]}")

print("\n=== 3. PROBE t=0 SILENCE DELAY OF L_det1 (T_sil = 0, 2, 4, 6, 8, 10, 12, 16, 20, 30, 50) ===")
# Trick: use p28 = -10.0 so L_det1, L_det2, L_det3 all start at -10.0, Wait: B2 and B3 hold -10.0!
# Better trick: test p28 = -18.0 with T_sil blocks of pure silence, followed by a 1-block -40 dBFS tone? No, B2 holds for 48 blks!
# Wait: How can we drop B2 and B3 BEFORE measuring L_det1? We can't drop B2 before 48 blks unless we probe T_sil >= 48!
# WAIT: What if we inject a -12 dBFS tone at b=0..1 (sets L_det1 = -18? No, -12 dBFS has Lf8 = -19.3 < -18)!
# Wait: inject a -5 dBFS tone at b=0 for 1 block (sets L_det1 = -12.3 > -18, while B2 stays -18 and B3 stays -18!),
# THEN silence for T_sil = 0, 2, 4, 6, 8, 10, 15, 20, 30, 50 blocks, and read L_ora(b) directly from DC probe on R!!
# Wait: that tests L_det1 after a burst, NOT cold silence at t=0.
# For cold silence at t=0: what if we put p28 = -18, run T_sil = 50, 55, 60, 70, 80 with:
#   (a) pure silence (0.0)
#   (b) -100 dBFS noise/DC
#   (c) -80 dBFS sine
#   (d) -75 dBFS sine
#   (e) -65 dBFS sine
# And compare L(b=T_sil+3) across (a)-(e)!
def bspline3(u):
    a = abs(u)
    if a < 1.0: return 2.0/3.0 - a*a + 0.5*a*a*a
    if a < 2.0: t = 2.0 - a; return t*t*t/6.0
    return 0.0
def pwl(L):
    if L <= -29.0: return 8.0
    if L <= -12.0: return -(8.0/17.0)*(L+12.0)
    return -(2.0/12.0)*(L+12.0)
def eval_bs(L):
    k0 = math.floor((L+12.0)/5.5)
    return sum(pwl(-12.0+5.5*k)*bspline3((L-(-12.0+5.5*k))/5.5) for k in range(k0-1, k0+3))
def inv_bs(gdb):
    lo, hi = -45.0, 20.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if eval_bs(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

for p28 in (-18.0, -24.0, -10.0):
    print(f"--- Cold silence (T_sil=50 vs 70) at p28={p28} ---")
    for T_sil in (50, 70):
        nb = T_sil + 10
        x = array.array("f", [0.0] * (2 * nb * 512))
        a40 = 10.0 ** (-40.0 / 20.0)
        for b in range(T_sil, nb):
            for k in range(512):
                i = b*512 + k
                s = a40 * math.sin(2.0*math.pi*1000.0*i/SR)
                x[2*i] = s; x[2*i+1] = s
        ref = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, p28)])
        pred = Stage01Norm.from_introspect("Norm", exp_reset_lkfs=p28).process_interleaved(x, 2, 512)
        b = T_sil + 3
        i0, i1 = b*512+256, b*512+512
        ei = sum(x[2*(j-144)]**2 + x[2*(j-144)+1]**2 for j in range(i0, i1))
        er = sum(ref[2*j]**2 + ref[2*j+1]**2 for j in range(i0, i1))
        ep = sum(pred[2*j]**2 + pred[2*j+1]**2 for j in range(i0, i1))
        Lo = inv_bs(10*math.log10(er/ei)); Lp = inv_bs(10*math.log10(ep/ei))
        print(f"  T_sil={T_sil}: Lo={Lo:.5f} Lp={Lp:.5f} (diff={Lp-Lo:+.5f} dB, equiv_blks={(Lp-Lo)/(-0.0170):.2f})")
