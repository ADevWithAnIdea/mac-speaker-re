import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
rdc = float(params[12289]["val"]); bl = float(params[12292]["val"])
mms = float(params[12293]["val"]) * 1e-3; rms = float(params[12294]["val"]); kms = float(params[12295]["val"])
vfs0 = float(params[1058816]["val"]); vlim0 = float(params[1058825]["val"])

# Build exact 5-band 319-tap FIR kernels for ch0
bcs = [float(params[1058833 + b]["val"]) for b in range(5)]
df = fs / 320.0
ks = [round(fc / df) for fc in bcs]
W = [[0.0] * 161 for _ in range(5)]
for k in range(161):
    if k <= ks[0]: W[0][k] = 1.0
    elif k >= ks[4]: W[4][k] = 1.0
    else:
        for b in range(4):
            if ks[b] <= k <= ks[b+1]:
                t = (k - ks[b]) / (ks[b+1] - ks[b])
                W[b][k] = 0.5 * (1.0 + math.cos(math.pi * t))
                W[b+1][k] = 0.5 * (1.0 - math.cos(math.pi * t))
                break
H_band = []
for b in range(5):
    hb = []
    for lag in range(-159, 160):
        s = W[b][0] + W[b][160] * ((-1) ** lag)
        for k in range(1, 160):
            s += 2.0 * W[b][k] * math.cos(2.0 * math.pi * k * lag / 320.0)
        hb.append(s / 320.0)
    H_band.append(hb)

# Exact bilinear H_v(z)
g0 = bl / (rdc * mms); d1 = (rms + bl*bl/rdc) / mms; w0sq = kms / mms
K = 2.0 * fs; K2 = K*K; a0 = K2 + d1*K + w0sq
vb0 = (g0*K)/a0; vb2 = -vb0; va1 = 2*(w0sq-K2)/a0; va2 = (K2-d1*K+w0sq)/a0

def waterfill(c, fixed, L, g_min):
    if sum(c) <= L: return [1.0]*5
    rem_L = L; sum_min = 0.0; max_c = 0.0; active = [False]*5
    for b in range(5):
        if fixed[b] or c[b] <= 0.0:
            rem_L -= c[b]
        else:
            active[b] = True; sum_min += g_min * c[b]
            if c[b] > max_c: max_c = c[b]
    if rem_L <= sum_min:
        return [g_min if active[b] else 1.0 for b in range(5)]
    lo, hi = 0.0, max_c
    for _ in range(54):
        mid = 0.5 * (lo + hi)
        val = sum(min(c[b], max(g_min*c[b], mid)) for b in range(5) if active[b])
        if val < rem_L: lo = mid
        else: hi = mid
    C = 0.5 * (lo + hi)
    return [min(1.0, max(g_min, C / c[b])) if active[b] else 1.0 for b in range(5)]

def sim_ch0(u_in, mode="peak", rel_ms=200.0, low_rel_ms=100.0, use_zero_init_hv=True, use_soft_knee=True, atk_margin=0.99, vel_max_db=11.0, ign_lo=True, ign_hi=True, hold_mode="prev_chunk"):
    N = len(u_in)
    # Precompute 5-band u_band[b][n] with latency 160 (centered at n-160)
    # u_band[b][n] = sum_{lag=-159..159} H_band[b][lag+159] * u_in[n - 160 + lag]
    u_band = [[0.0]*N for _ in range(5)]
    # Fast enough for N<=8192? Use zero-check!
    nz = [i for i, v in enumerate(u_in) if v != 0.0]
    if len(nz) <= 10:
        for idx in nz:
            val = u_in[idx]
            for b in range(5):
                hb = H_band[b]
                for lag in range(-159, 160):
                    dst = idx + 160 - lag
                    if 0 <= dst < N:
                        u_band[b][dst] += val * hb[lag + 159]
    else:
        for b in range(5):
            hb = H_band[b]
            ub = u_band[b]
            for n in range(N):
                base = n - 319
                acc = 0.0
                for j in range(319):
                    k = base + j
                    if 0 <= k < N:
                        acc += u_in[k] * hb[j]
                ub[n] = acc

    # Delayed u_band by POST_DELAY = 192
    u_del = [[0.0]*192 + u_band[b][:-192] for b in range(5)]

    # Continuous H_v(z) on u_band[b] (if not zero-init)
    v_cont = [[0.0]*N for _ in range(5)]
    for b in range(5):
        z1 = z2 = 0.0
        for n in range(N):
            vv = u_band[b][n] * vfs0
            y = vb0 * vv + z1; z1 = -va1 * y + z2; z2 = vb2 * vv - va2 * y
            v_cont[b][n] = y

    eff_amp = 1.0 - 10.0**(-36.0/20.0)
    g_vel_min = 10.0**(-vel_max_db/20.0)
    alpha_fast = math.exp(-math.log(100.0) / (rel_ms * 1e-3 * fs))
    alpha_low  = math.exp(-math.log(100.0) / (low_rel_ms * 1e-3 * fs))
    ramp = [0.5 * (1.0 - math.cos(math.pi * (k + 1) / 160.0)) for k in range(160)]

    g_cur = [1.0]*5
    g_prev_wf = [1.0]*5
    y_out = [0.0]*N

    for c0 in range(0, N, 256):
        c1 = min(c0 + 256, N)
        # Solve water-filling for this chunk!
        g_wf = [1.0]*5
        if mode == "peak":
            # Worst sample in chunk [c0..c1-1]
            # Wait: test taking per-band min across ALL violating samples in chunk vs worst single sample!
            for n in range(c0, c1):
                s = sum(u_band[b][n] for b in range(5))
                if abs(s) > eff_amp:
                    sgn = 1.0 if s >= 0 else -1.0
                    cb = [sgn * u_band[b][n] for b in range(5)]
                    gp = waterfill(cb, [False]*5, eff_amp, 0.0)
                    for b in range(5):
                        if gp[b] < g_wf[b]: g_wf[b] = gp[b]
        elif mode == "vel":
            fixed = [ign_lo, False, False, False, ign_hi]
            # Compute v_chk[b][0..255]
            if use_zero_init_hv:
                # Zero-init H_v(z) on u_band[b] starting at c0 - 160!
                v_chk = [[0.0]*(c1 - c0) for _ in range(5)]
                pre = 160
                for b in range(5):
                    z1 = z2 = 0.0
                    ub = u_band[b]
                    vc = v_chk[b]
                    for k in range(pre + (c1 - c0)):
                        idx = c0 - pre + k
                        vv = ub[idx] * vfs0 if 0 <= idx < N else 0.0
                        y = vb0 * vv + z1; z1 = -va1 * y + z2; z2 = vb2 * vv - va2 * y
                        if k >= pre:
                            vc[k - pre] = y
            else:
                v_chk = [v_cont[b][c0:c1] for b in range(5)]
            for k in range(c1 - c0):
                s = sum(v_chk[b][k] for b in range(5))
                av = abs(s)
                if av > 0.95 * vlim0:
                    sgn = 1.0 if s >= 0 else -1.0
                    cb = [sgn * v_chk[b][k] for b in range(5)]
                    if use_soft_knee:
                        x = av / vlim0
                        L = vlim0 * (1.0 - 0.05 * math.exp(-20.0 * (x - 0.95)))
                    else:
                        L = vlim0
                    gv = waterfill(cb, fixed, L, g_vel_min)
                    for b in range(5):
                        if gv[b] < g_wf[b]: g_wf[b] = gv[b]

        # Combine with previous chunk's un-margined g_prev_wf!
        # Wait: if g_wf[b] < g_cur[b] -> attack over 160 samples to atk_margin * g_wf[b], then hold to c1!
        # Else -> release exponentially toward min(g_wf[b], g_prev_wf[b]) over [c0..c1-1]!
        g_floor = [min(g_wf[b], g_prev_wf[b]) for b in range(5)]
        g_atk_tgt = [None]*5
        g_atk_src = [0.0]*5
        for b in range(5):
            if g_wf[b] < g_cur[b]:
                g_atk_src[b] = g_cur[b]
                g_atk_tgt[b] = max(g_vel_min if mode == "vel" else 0.0, atk_margin * g_wf[b])

        for i in range(c0, c1):
            k = i - c0
            acc = 0.0
            for b in range(5):
                if g_atk_tgt[b] is not None:
                    if k < 160:
                        g_cur[b] = g_atk_src[b] + ramp[k] * (g_atk_tgt[b] - g_atk_src[b])
                    else:
                        g_cur[b] = g_atk_tgt[b]
                else:
                    al = alpha_low if b == 0 else alpha_fast
                    gf = g_floor[b]
                    if g_cur[b] < gf:
                        g_cur[b] = gf - al * (gf - g_cur[b])
                acc += g_cur[b] * u_del[b][i]
            y_out[i] = acc
        g_prev_wf = g_wf
    return array.array("f", y_out)

print("=== 1. PeakOnly 2-tone (450 + 900 Hz): old 42.53 dB -> new model! ===")
ov_pk = [("LSM", 1048580, 1.0), ("LSM", 1048590, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0)]
N8 = 8192
xp2 = array.array("f", [0.0]*(N8*4))
u2 = [0.0]*N8
for i in range(N8):
    u2[i] = min(1.0, i/500.0) * (0.9*math.sin(2*math.pi*450*i/fs) + 0.7*math.sin(2*math.pi*900*i/fs))
    xp2[i*4] = u2[i]
ref_p2 = oracle.run_box("LSM", xp2, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
ref_p2_c0 = array.array("f", [ref_p2[i*4] for i in range(N8)])
pred_p2 = sim_ch0(u2, mode="peak", atk_margin=0.99)
print(oracle.fmt_cmp("PeakOnly 2-tone (450+900 Hz) NEW", oracle.compare_f32(ref_p2_c0, pred_p2)))

print("\n=== 2. VelOnly impulse=1.0: old 26.94 dB -> new model! ===")
ov_v0 = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0)]
ui = [0.0]*4096; ui[2048] = 1.0
xi = array.array("f", [0.0]*(4096*4)); xi[2048*4] = 1.0
ov_v_all = ov_v0 + [("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0)]
ref_vi = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v_all)
ref_vi_c0 = array.array("f", [ref_vi[i*4] for i in range(4096)])
for am in (1.00, 0.99):
    pr = sim_ch0(ui, mode="vel", use_zero_init_hv=True, use_soft_knee=True, atk_margin=am, vel_max_db=40.0, ign_lo=False, ign_hi=False)
    print(oracle.fmt_cmp(f"VelOnly imp=1.0 (zero_init, soft, am={am})", oracle.compare_f32(ref_vi_c0, pr)))

print("\n=== 3. VelOnly 521Hz@0.2 + 600Hz@0.1 (CompRes=0): old 45.35 dB -> new model! ===")
uv = [min(1.0, i/500.0)*(0.20*math.sin(2*math.pi*521*i/fs) + 0.10*math.sin(2*math.pi*600*i/fs)) for i in range(N8)]
xv = array.array("f", [0.0]*(N8*4))
for i in range(N8): xv[i*4] = uv[i]
ref_v2 = oracle.run_box("LSM", xv, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v0)
ref_v2_c0 = array.array("f", [ref_v2[i*4] for i in range(N8)])
for zi in (True, False):
    for am in (1.00, 0.99):
        pr = sim_ch0(uv, mode="vel", use_zero_init_hv=zi, use_soft_knee=True, atk_margin=am, vel_max_db=11.0, ign_lo=True, ign_hi=True)
        print(oracle.fmt_cmp(f"VelOnly 521+600 (zi={zi}, am={am})", oracle.compare_f32(ref_v2_c0, pr)))

print("\n=== 4. VelOnly 150Hz & 4000Hz (where old model was off by 10-15%!) ===")
for f_hz, amp in ((150.0, 0.35), (4000.0, 0.80)):
    uf = [min(1.0, i/1000.0)*amp*math.sin(2*math.pi*f_hz*i/fs) for i in range(N8)]
    xf = array.array("f", [0.0]*(N8*4))
    for i in range(N8): xf[i*4] = uf[i]
    rf = oracle.run_box("LSM", xf, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v_all)
    rf_c0 = array.array("f", [rf[i*4] for i in range(N8)])
    for zi in (True, False):
        pr = sim_ch0(uf, mode="vel", use_zero_init_hv=zi, use_soft_knee=True, atk_margin=0.99, vel_max_db=40.0, ign_lo=False, ign_hi=False)
        print(oracle.fmt_cmp(f"VelOnly {f_hz:.0f}Hz (zi={zi})", oracle.compare_f32(rf_c0, pr)))
