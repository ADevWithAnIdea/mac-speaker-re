"""Probe 159: Test exact hi=6/7 + LR2 + Foster + soft/hard controller vs Oracle on TempOnly tweeter & woofer!"""
import sys, math
from array import array

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0; BS = 256; DT = BS / SR
praw = oracle.get_box_params("AID37_general", "LSM")
pv = {k: v["val"] for k, v in praw.items()}
ov_t = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,1.0),("LSM",1048587,0.0)]
ov_off = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]

def build_admittance_iir(rdc, bl, mms_g, rms, kms, en_lr2, rle2, le, le2, fs):
    """Exact bilinear transform of Y(s) = 1 / Ze(s) into a normalized 4th-order DF-II-T filter!
    Ze(s) = Rdc + (Bl^2 * s) / (Mms*s^2 + Rms*s + Kms) + [s*Le + (s*Le2*RLe2)/(s*Le2 + RLe2)]
    Returns (b[5], a[5]) with a[0] = 1.0."""
    mms = mms_g * 1e-3
    # Polynomial helpers: p[k] is coeff of s^k
    def pmul(p, q):
        r = [0.0] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q):
                r[i + j] += a * b
        return r
    def padd(p, q):
        n = max(len(p), len(q))
        return [(p[i] if i < len(p) else 0.0) + (q[i] if i < len(q) else 0.0) for i in range(n)]

    # Mechanical denom: Dm(s) = Kms + Rms*s + Mms*s^2; Zm(s) = (Bl^2 * s) / Dm(s)
    Dm = [kms, rms, mms]
    Nm = [0.0, bl * bl]

    if en_lr2 and le2 > 0.0 and rle2 > 0.0:
        # Ze0(s) = Rdc + s*Le + (s*Le2*RLe2)/(RLe2 + s*Le2)
        #        = (Rdc*RLe2 + (Rdc*Le2 + RLe2*(Le+Le2))*s + Le*Le2*s^2) / (RLe2 + Le2*s)
        De = [rle2, le2]
        Ne = [rdc * rle2, rdc * le2 + rle2 * (le + le2), le * le2]
    else:
        De = [1.0]
        Ne = [rdc]

    # Ze(s) = (Ne*Dm + Nm*De) / (De*Dm)  =>  Y(s) = (De*Dm) / (Ne*Dm + Nm*De)
    num_s = pmul(De, Dm)
    den_s = padd(pmul(Ne, Dm), pmul(Nm, De))
    deg = max(len(num_s), len(den_s)) - 1
    while len(num_s) <= deg: num_s.append(0.0)
    while len(den_s) <= deg: den_s.append(0.0)

    # Bilinear transform: s = c * (1 - z^-1) / (1 + z^-1), c = 2*fs
    # Multiply by (1 + z^-1)^deg: coeff of s^k becomes c^k * (1 - z^-1)^k * (1 + z^-1)^(deg - k)
    c = 2.0 * fs
    def poly_pow(base, e):
        r = [1.0]
        for _ in range(e): r = pmul(r, base)
        return r
    bz = [0.0] * (deg + 1)
    az = [0.0] * (deg + 1)
    for k in range(deg + 1):
        term = pmul(poly_pow([1.0, -1.0], k), poly_pow([1.0, 1.0], deg - k))
        ck = c ** k
        for i, v in enumerate(term):
            bz[i] += num_s[k] * ck * v
            az[i] += den_s[k] * ck * v
    a0 = az[0]
    bz = [v / a0 for v in bz]
    az = [v / a0 for v in az]
    while len(bz) < 5: bz.append(0.0)
    while len(az) < 5: az.append(0.0)
    return bz, az

# Verify bilinear Y(z) frequency response against exact analog 1/Ze(jw) across 50Hz..12kHz!
print("=== 1. Verify exact 4th-order bilinear Y(z) vs analog Re(1/Ze(jw)) ===")
for name, hi in [("Woofer hi=6", 6), ("Tweeter hi=7", 7)]:
    rdc = pv[(hi<<10)|1]; bl = pv[(hi<<10)|4]; mms_g = pv[(hi<<10)|5]
    rms = pv[(hi<<10)|6]; kms = pv[(hi<<10)|7]
    en_lr2 = pv[(hi<<10)|13] > 0.5; rle2 = pv[(hi<<10)|15]; le = pv[(hi<<10)|16]; le2 = pv[(hi<<10)|17]
    bz, az = build_admittance_iir(rdc, bl, mms_g, rms, kms, en_lr2, rle2, le, le2, SR)
    errs = []
    for f in [100.0, 521.0, 1000.0, 4000.0, 10000.0]:
        w = 2.0 * math.pi * f
        Zm = complex(rms, w * mms_g * 1e-3 - kms / w)
        Ze = complex(rdc, 0.0) + (bl * bl) / Zm
        if en_lr2:
            jwL2 = complex(0.0, w * le2)
            Ze += complex(0.0, w * le) + (jwL2 * rle2) / (jwL2 + rle2)
        re_ana = (1.0 / Ze).real
        zinv = complex(math.cos(-w/SR), math.sin(-w/SR))
        nz = sum(bz[k] * (zinv ** k) for k in range(5))
        dz = sum(az[k] * (zinv ** k) for k in range(5))
        re_dig = (nz / dz).real
        errs.append(f"{f:.0f}Hz:{(re_dig/re_ana - 1.0)*100:+.3f}%")
    print(f"  {name:14s}: " + "  ".join(errs))

# 2. Simulate closed-loop thermal controller on probe11 TempOnly tweeter & woofer
def run_test(label, ch, freq, amp_h, heat_s, cool_s, amp_c):
    n1 = int(heat_s * SR)
    N = int((heat_s + cool_s) * SR)
    x4 = array("f", [0.0] * (4 * N))
    w = 2.0 * math.pi * freq / SR
    for i in range(N):
        x4[4 * i + ch] = (amp_h if i < n1 else amp_c) * math.sin(w * i)
    y_ref = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_t)[ch::4]
    y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_off)[ch::4]

    is_tw = (ch >= 2); hi_sp = 7 if is_tw else 6; hi_th = 19 if is_tw else 18
    rdc = pv[(hi_sp<<10)|1]; bl = pv[(hi_sp<<10)|4]; mms_g = pv[(hi_sp<<10)|5]
    rms = pv[(hi_sp<<10)|6]; kms = pv[(hi_sp<<10)|7]
    en_lr2 = pv[(hi_sp<<10)|13] > 0.5; rle2 = pv[(hi_sp<<10)|15]; le = pv[(hi_sp<<10)|16]; le2 = pv[(hi_sp<<10)|17]
    bz, az = build_admittance_iir(rdc, bl, mms_g, rms, kms, en_lr2, rle2, le, le2, SR)

    vgain = pv[(1034 + ch) * 1024]
    rth_vc = pv[(hi_th<<10)|3]; tau_vc = pv[(hi_th<<10)|4]
    rth_mg = pv[(hi_th<<10)|5]; tau_mg = pv[(hi_th<<10)|6]
    t_amb  = pv[(hi_th<<10)|7]
    t_soft = pv[(1034 + ch) * 1024 + 4]
    t_hard = pv[(1034 + ch) * 1024 + 3]
    t_head = pv[(1034 + ch) * 1024 + 26]
    t_lim  = t_hard + t_head
    g_floor = 10.0 ** (-pv[(1034 + ch) * 1024 + 25] / 20.0)
    a_vc = math.exp(-DT / tau_vc); a_mg = math.exp(-DT / tau_mg)
    alpha_slow = 1.0 - math.exp(-math.log(100.0) * DT / (pv[1048578] * 1e-3))

    # Run sample-by-sample IIR + 256-sample chunk thermal controller
    z = [0.0, 0.0, 0.0, 0.0]
    dTv = dTm = 0.0
    g_cur = 1.0
    g_ramp_s = 1.0; g_ramp_t = 1.0; ramp_pos = -1
    ramp_lut = [0.5 * (1.0 - math.cos(math.pi * k / 160.0)) for k in range(160)]
    y_pred = array("f", [0.0] * N)
    xc = x4[ch::4]
    nblk = N // BS

    for b in range(nblk):
        base = b * BS
        # 1. Measure un-delayed electrical power P_unlim and P_actual
        # Feed un-delayed x * g_cur into Y(z) (wait: compute P_unit from x, scale by g_cur^2 for actual!)
        sum_p_unit = 0.0
        for k in range(BS):
            v = xc[base + k] * vgain
            # DF-II-T 4th order
            curr = bz[0] * v + z[0]
            z[0] = bz[1] * v - az[1] * curr + z[1]
            z[1] = bz[2] * v - az[2] * curr + z[2]
            z[2] = bz[3] * v - az[3] * curr + z[3]
            z[3] = bz[4] * v - az[4] * curr
            sum_p_unit += v * curr
        p_unit = max(sum_p_unit / BS, 0.0)
        p_act = p_unit * g_cur * g_cur

        # 2. Advance Foster RC
        dTv = a_vc * dTv + (1.0 - a_vc) * rth_vc * p_act
        dTm = a_mg * dTm + (1.0 - a_mg) * rth_mg * p_act
        T = t_amb + dTv + dTm

        # 3. Compute g_tgt
        g_tgt = 1.0
        if T >= t_lim:
            # Equilibrium power to keep T_vc <= t_hard (or t_lim)
            # Note: p156 showed T_eq_vc at end of 1st hard cut is ~t_hard (134.5C)!
            p_allow = max((t_hard - t_amb - dTm) / rth_vc, 1e-6)
            g_eq = math.sqrt(min(p_allow / max(p_unit, 1e-9), 1.0))
            # Smooth 4-block approach (alpha ~ 0.48 per block)
            g_tgt = g_cur + 0.48 * (g_eq - g_cur)
        elif T >= t_soft:
            # Exact power-law soft curve from p155: -ln(g_tgt) = 0.0112 * (T - t_soft)^1.52 / (t_hard - t_soft)
            dt_s = T - t_soft
            g_tgt = math.exp(-0.0112 * (dt_s ** 1.52) / max(t_hard - t_soft, 1.0))
        if g_tgt < g_floor:
            g_tgt = g_floor

        # 4. Attack (0.99 * g_tgt over 160 samples) vs Slow release
        if g_tgt < g_cur - 1e-9:
            g_ramp_s = g_cur
            t99 = max(0.99 * g_tgt, g_floor) if T < t_lim else max(g_tgt, g_floor)
            g_ramp_t = t99
            ramp_pos = 0
        else:
            ramp_pos = -1
            # Slow release toward g_tgt
            if g_cur < g_tgt:
                g_cur += alpha_slow * (g_tgt - g_cur)

        # 5. Apply gain to delayed y0 (which has exact 352-sample delay + comp)
        for k in range(BS):
            if ramp_pos >= 0:
                gt = g_ramp_s + ramp_lut[ramp_pos] * (g_ramp_t - g_ramp_s)
                g_cur = gt
                ramp_pos += 1
                if ramp_pos >= 160:
                    ramp_pos = -1
                    g_cur = g_ramp_t
            else:
                gt = g_cur
            y_pred[base + k] = y0[base + k] * gt

    r_full = oracle.compare_f32(y_ref, y_pred)
    # Also check SNR BEFORE 2nd hard cut (first 2.0s on Tw, first 3.0s on Wf)!
    n_pre = int((2.0 if is_tw else 3.0) * SR)
    r_pre = oracle.compare_f32(array("f", y_ref[:n_pre]), array("f", y_pred[:n_pre]))
    print(f"  {label:20s}: FULL snr={r_full['snr_db']:6.2f} dB max={r_full['max_abs']:.5f}  |  PRE-2ND-CUT snr={r_pre['snr_db']:6.2f} dB max={r_pre['max_abs']:.5f}")

print("\n=== 2. Closed-loop thermal SNR vs Oracle on probe11 TempOnly ===")
run_test("Tw 4k@0.25 (3s+3s)", 2, 4000.0, 0.25, 3.0, 3.0, 0.01)
run_test("Wf 1k@0.85 (6s+2s)", 0, 1000.0, 0.85, 6.0, 2.0, 0.05)
