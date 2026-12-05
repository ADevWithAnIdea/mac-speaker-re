import array, math, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
DC = 1.0 / 65536.0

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

print("=== 1. FINE B-SPLINE SCAN AROUND -29 dB AND -12 dB ===")
x_dc = array.array("f", [DC] * (2 * 512))
for L in [-39.5, -38.0, -36.0, -34.5, -33.0, -31.5, -30.5, -30.0, -29.5, -29.2, -29.0, -28.8, -28.5, -28.0, -27.0, -25.0, -21.0, -16.0, -13.0, -12.5, -12.0, -11.5, -11.0, -8.0, -3.0]:
    ref = oracle.run_box("Norm", x_dc, 2, block_size=512, overrides=[("Norm", 28, float(L))])
    pred = Stage01Norm.from_introspect("Norm", exp_reset_lkfs=float(L)).process_interleaved(x_dc, 2, 512)
    res = oracle.compare_f32(ref, pred)
    gr = ref[2*511] / DC
    gp = pred[2*511] / DC
    err_db = 20.0 * math.log10(gp / gr)
    print(f"  L={L:6.2f}: ulp={res['max_ulp']:3d} err_db={err_db:+.8f} (g_ora={gr:.8f}, g_prd={gp:.8f})")

print("\n=== 2. SURGICAL ERROR ATTRIBUTION ON ALL 5 REAL TRACKS (bs=512) ===")
clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
for clip in clips:
    d = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(d / "00_in.f32")
    ref = oracle.read_f32(d / "01_Norm.f32")
    pred = Stage01Norm.from_introspect("Norm").process_interleaved(xin, 2, 512)
    nf = len(xin) // 2
    nb = nf // 512
    blk_err = []
    tot_e2 = 0.0
    tot_s2 = 0.0
    for b in range(nb):
        i0, i1 = b*512, (b+1)*512
        e2 = 0.0; s2 = 0.0; ma = 0.0
        for i in range(i0, i1):
            for ch in (0, 1):
                r = ref[2*i+ch]; p = pred[2*i+ch]
                df = p - r
                e2 += df*df; s2 += r*r
                if abs(df) > ma: ma = abs(df)
        tot_e2 += e2; tot_s2 += s2
        # Gain error at second half of block
        er = sum(ref[2*i]**2 + ref[2*i+1]**2 for i in range(i0+256, i1))
        ep = sum(pred[2*i]**2 + pred[2*i+1]**2 for i in range(i0+256, i1))
        ei = sum(xin[2*(i-144)]**2 + xin[2*(i-144)+1]**2 for i in range(i0+256, i1)) if i0 >= 144 else 0.0
        gd_o = 10*math.log10(er/ei) if (ei > 1e-12 and er > 1e-18) else 0.0
        gd_p = 10*math.log10(ep/ei) if (ei > 1e-12 and ep > 1e-18) else 0.0
        Lo = inv_bs(gd_o) if ei > 1e-12 else 0.0
        Lp = inv_bs(gd_p) if ei > 1e-12 else 0.0
        blk_err.append((e2, b, ma, gd_o, gd_p, Lo, Lp))
    # Group into 32-block (~0.34s) windows to find top error intervals
    win_err = []
    for w0 in range(0, nb, 32):
        w1 = min(nb, w0+32)
        we2 = sum(blk_err[b][0] for b in range(w0, w1))
        wma = max(blk_err[b][2] for b in range(w0, w1))
        wb = max(range(w0, w1), key=lambda b: blk_err[b][0])
        win_err.append((we2, w0, w1-1, wma, wb))
    win_err.sort(reverse=True)
    snr = 10*math.log10(tot_s2/max(tot_e2, 1e-30))
    print(f"\n--- {clip} (SNR={snr:.2f} dB, total blocks={nb}) ---")
    for we2, w0, w1, wma, wb in win_err[:5]:
        _, _, _, gdo, gdp, Lo, Lp = blk_err[wb]
        pct = 100.0 * we2 / max(tot_e2, 1e-30)
        print(f"  b=[{w0:4d}..{w1:4d}] ({pct:5.1f}% of E^2, peak@b={wb:4d}, max_abs={wma:.3e}): "
              f"G_ora={gdo:+6.3f} G_prd={gdp:+6.3f} (dG={gdp-gdo:+6.3f} dB) | L_ora={Lo:7.3f} L_prd={Lp:7.3f} (dL={Lp-Lo:+6.3f})")

print("\n=== 3. BRANCH 3 ISOLATION PROBE ERROR PROFILES ===")
# 3a: step-down -14 -> -34
n_seg = 120 * 4096
a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0)
x_b3 = array.array("f", [0.0]*(2*2*n_seg))
for i in range(2*n_seg):
    s = math.sin(2*math.pi*1000.0*i/SR)*(a14 if i < n_seg else a34)
    x_b3[2*i] = s; x_b3[2*i+1] = s
r_b3 = oracle.run_box("Norm", x_b3, 2, block_size=512)
p_b3 = Stage01Norm.from_introspect("Norm").process_interleaved(x_b3, 2, 512)
print("--- B3 step-down -14->-34 dBFS (sampled every 4096-blk k) ---")
for k in [1,2,3,4,5,6,7,8,9,10,12,15,20,40,80,119,120,125,130,135,140,150,160,180,200,235]:
    b = k*8
    i0, i1 = b*512+256, b*512+512
    ei = sum(x_b3[2*(i-144)]**2 + x_b3[2*(i-144)+1]**2 for i in range(i0, i1))
    er = sum(r_b3[2*i]**2 + r_b3[2*i+1]**2 for i in range(i0, i1))
    ep = sum(p_b3[2*i]**2 + p_b3[2*i+1]**2 for i in range(i0, i1))
    Lo = inv_bs(10*math.log10(er/ei)); Lp = inv_bs(10*math.log10(ep/ei))
    print(f"  k={k:3d} (b={b:4d}): Lo={Lo:7.3f} Lp={Lp:7.3f} (dL={Lp-Lo:+6.3f})")

# 3c: quiet-onset -1.5 dB
n_sil = 100*512; n_q = 50*512; a40 = 10.0**(-40.0/20.0)
x_on = array.array("f", [0.0]*(2*(n_sil+n_q)))
for i in range(n_sil, n_sil+n_q):
    s = math.sin(2*math.pi*1000.0*i/SR)*a40
    x_on[2*i] = s; x_on[2*i+1] = s
r_on = oracle.run_box("Norm", x_on, 2, block_size=512)
p_on = Stage01Norm.from_introspect("Norm").process_interleaved(x_on, 2, 512)
print("--- B3 quiet-onset -1.5 dB (b=100..149) ---")
for b in [101,102,103,104,105,110,120,130,140,148]:
    i0, i1 = b*512+256, b*512+512
    ei = sum(x_on[2*(i-144)]**2 + x_on[2*(i-144)+1]**2 for i in range(i0, i1))
    er = sum(r_on[2*i]**2 + r_on[2*i+1]**2 for i in range(i0, i1))
    ep = sum(p_on[2*i]**2 + p_on[2*i+1]**2 for i in range(i0, i1))
    Lo = inv_bs(10*math.log10(er/ei)); Lp = inv_bs(10*math.log10(ep/ei))
    print(f"  b={b:3d}: Lo={Lo:7.3f} Lp={Lp:7.3f} (dL={Lp-Lo:+6.3f})")
