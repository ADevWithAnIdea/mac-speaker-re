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

def measure_blocks(ref, bs, start_blk=0):
    n = len(ref) // 2
    out = []
    for b in range(start_blk, n // bs):
        i0 = b * bs
        g1 = ref[2 * (i0 + bs - 1) + 1] / DC_PROBE
        g2 = ref[2 * (i0 + bs - 2) + 1] / DC_PROBE
        u = (g1 + a1_200 * g2) / (2.0 * b0_200)
        out.append((b, inv_curve(20.0 * math.log10(u)), u))
    return out

def probe_sc_hp_exact():
    print("=== 1. SIDECHAIN HPF & BS.1770 EXACT COEFFICIENTS (60, 80, 100, 150, 200, 1000, 12000 Hz) ===")
    # Use 0.45 s = 21600 samples (~15 time constants of 30ms -> steady state to 3e-7!)
    # Compare sc_hp=1 vs sc_hp=0 directly to isolate |H_sc2_hp(f)|^2 / |H_sc2_rlb(f)|^2!
    n = 21600
    for freq in (60.0, 80.0, 100.0, 150.0, 200.0, 500.0, 1000.0, 4000.0, 12000.0):
        x = array.array("f", [0.0] * (2 * n))
        for i in range(n):
            x[2 * i] = math.sin(2.0 * math.pi * freq * i / SR)
            x[2 * i + 1] = DC_PROBE
        ref0 = oracle.run_box("Norm", x, 2, block_size=64, overrides=[("Norm", 6, 0.0), ("Norm", 10, 0.0), ("Norm", 28, -30.0)])
        ref1 = oracle.run_box("Norm", x, 2, block_size=64, overrides=[("Norm", 6, 0.0), ("Norm", 10, 1.0), ("Norm", 28, -30.0)])
        # Measure last block
        b_last = (n // 64) - 1
        i0 = b_last * 64
        def getL(r):
            g1 = r[2 * (i0 + 63) + 1] / DC_PROBE
            g2 = r[2 * (i0 + 62) + 1] / DC_PROBE
            u = (g1 + a1_200 * g2) / (2.0 * b0_200)
            return inv_curve(20.0 * math.log10(u))
        L0 = getL(ref0)
        L1 = getL(ref1)
        diff_oracle = L1 - L0  # exact dB difference between sc_hp=1 and sc_hp=0!

        # Theoretical ratios for different HPF designs:
        w = 2.0 * math.pi * freq / SR
        ejw = complex(math.cos(-w), math.sin(-w))
        ej2w = ejw * ejw
        H_rlb = (1.0 - 2.0*ejw + 1.0*ej2w) / (1.0 + (-1.99004745483398)*ejw + 0.99007225036621*ej2w)

        def h_mag_db(b0, b1, b2, a1, a2):
            H = (b0 + b1*ejw + b2*ej2w) / (1.0 + a1*ejw + a2*ej2w)
            return 20.0 * math.log10(abs(H))

        # Design A: 2nd-order Butterworth bilinear at 80 Hz (Q = 1/sqrt(2))
        k = math.tan(math.pi * 80.0 / SR)
        nrm = 1.0 / (1.0 + math.sqrt(2.0)*k + k*k)
        d_bw = h_mag_db(nrm, -2*nrm, nrm, 2*(k*k - 1)*nrm, (1 - math.sqrt(2.0)*k + k*k)*nrm) - 20*math.log10(abs(H_rlb))

        # Design B: RBJ HPF at 80 Hz, Q = 1/sqrt(2) (actually identical to bilinear Butterworth!)
        # Design C: 2nd-order Butterworth with Q = 0.707
        nrm07 = 1.0 / (1.0 + (1.0/0.707)*k + k*k)
        d_q07 = h_mag_db(nrm07, -2*nrm07, nrm07, 2*(k*k - 1)*nrm07, (1 - (1.0/0.707)*k + k*k)*nrm07) - 20*math.log10(abs(H_rlb))

        # Design D: BS.1770 RLB HPF PLUS 80 Hz HPF? No, earlier we saw it replaces! Check 1st-order vs 2nd-order!
        # Wait: what about normalized gain (b0=1, b1=-2, b2=1 without nrm, like BS.1770 RLB)?
        d_nonrm = h_mag_db(1.0, -2.0, 1.0, 2*(k*k - 1)*nrm, (1 - math.sqrt(2.0)*k + k*k)*nrm) - 20*math.log10(abs(H_rlb))

        # Design E: BS.1770-4 exact formula for RLB at fc=80Hz (Q=0.5? No, RLB is Q=0.500327!)
        # Wait: what is BS.1770 RLB Q? a1=-1.99004745483398, a2=0.99007225036621 -> let's compute!
        # What if 80 Hz HPF is cascaded AFTER RLB (or replaces RLB with Q=1/sqrt(2) AND exact prewarping)?
        # Wait: check 12000 Hz! At 12000 Hz, diff_oracle tells us the EXACT high-frequency gain ratio!
        print(f"  f={freq:7.1f} Hz: L1-L0={diff_oracle:+10.6f} | err_bw={diff_oracle-d_bw:+.6f}  err_q07={diff_oracle-d_q07:+.6f}  err_nonrm={diff_oracle-d_nonrm:+.6f}")

def probe_b1_tau_and_offset():
    print("\n=== 2. EXACT BRANCH 1 TIME CONSTANT & OFFSET ON 12 kHz (bs=64, sc_hp=0, param 28=-35) ===")
    # On 12 kHz with sc_hp=0, power is perfectly flat after first few samples -> pure exponential rise!
    n = 4096
    x = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        x[2 * i] = math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    ref = oracle.run_box("Norm", x, 2, block_size=64, overrides=[("Norm", 6, 0.0), ("Norm", 10, 0.0), ("Norm", 28, -35.0)])
    blks = measure_blocks(ref, 64)
    # Run exact sample-by-sample BS.1770 Stage 1 + RLB HPF (with reset after blk 0) and fit alpha & offset!
    b1_0, b1_1, b1_2 = 1.53512485958697, -2.69169618940638, 1.19839281085285
    a1_1, a1_2 = -1.69065929318241, 0.73248077421585
    b2_0, b2_1, b2_2 = 1.0, -2.0, 1.0
    a2_1, a2_2 = -1.99004745483398, 0.99007225036621
    z1_1 = z1_2 = z2_1 = z2_2 = 0.0
    p = []
    for i in range(n):
        if i == 64:
            z1_1 = z1_2 = z2_1 = z2_2 = 0.0
        xi = x[2 * i]
        t = b1_0 * xi + z1_1
        z1_1 = b1_1 * xi - a1_1 * t + z1_2
        z1_2 = b1_2 * xi - a1_2 * t
        w = b2_0 * t + z2_1
        z2_1 = b2_1 * t - a2_1 * w + z2_2
        z2_2 = b2_2 * t - a2_2 * w
        p.append(w * w)

    # Test several candidate 1-pole formulas!
    cands = [
        ("exp(-1/1440) -8.0", math.exp(-1.0 / (SR * 0.030)), -8.0),
        ("exp(-1/1440) -8.0017", math.exp(-1.0 / (SR * 0.030)), -8.0017),
        ("exp(-1/(48000*0.030)) f32", struct.unpack("f", struct.pack("f", math.exp(-1.0 / (SR * 0.030))))[0], -8.0),
        ("bilinear fc=1/(2pi*0.030)", None, -8.0),
        ("1/(1+1/1440)", 1.0 / (1.0 + 1.0 / (SR * 0.030)), -8.0),
    ]
    for name, alp, off in cands:
        if alp is not None:
            pf = 0.0
            vals = []
            for i in range(n):
                pf = alp * pf + (1.0 - alp) * p[i]
                if i % 64 == 0:
                    vals.append(10.0 * math.log10(max(pf, 1e-18)) + off)
        else:
            # 1st-order bilinear LPF at fc = 1/(2*pi*0.030)
            k = math.tan(math.pi * (1.0 / (2.0 * math.pi * 0.030)) / SR)
            b0 = k / (1.0 + k)
            a1 = (k - 1.0) / (1.0 + k)
            z = 0.0
            vals = []
            for i in range(n):
                out = b0 * p[i] + z
                z = b0 * p[i] - a1 * out
                if i % 64 == 0:
                    vals.append(10.0 * math.log10(max(out, 1e-18)) + off)
        # Compare blk 1..60 (note blk b evaluates at i = 64*b!)
        errs = [blks[b][1] - vals[b] for b in range(1, 60)]
        print(f"  {name:26s}: blk1={errs[0]:+.6f}  blk2={errs[1]:+.6f}  blk5={errs[4]:+.6f}  blk15={errs[14]:+.6f}  blk59={errs[58]:+.6f}  max_abs={max(abs(e) for e in errs):.6f}")

def probe_b1_hold_and_release():
    print("\n=== 3. EXACT BRANCH 1 HOLD & ADAPTIVE RELEASE (12 kHz burst -> drop to -40 dBFS & silence) ===")
    # 0.15s loud (7200 samples = 112.5 blocks of 64), then 1.2s quiet/silence (57600 samples = 900 blocks)
    # Wait: keep total <= 0.8s so Branch 2 (98*512 = 50176 samples = 1.045s) doesn't trigger!
    # Wait: even better, make loud burst only 0.20s (9600 samples = 18.75 blocks of 512, way below 49 blocks of 512 needed for median!)
    # Then Branch 2 median stays at quiet level, AND Branch 3 stays below -18 if we start param 28 = -30!
    n_on = 9600   # 0.20 s (150 blocks of 64)
    n_off = 48000 # 1.00 s (750 blocks of 64)
    n = n_on + n_off
    for drop_name, amp_off in [("to_silence", 0.0), ("to_-40dBFS", 0.01), ("to_-20dBFS", 0.1)]:
        x = array.array("f", [0.0] * (2 * n))
        for i in range(n):
            a = 1.0 if i < n_on else amp_off
            x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
            x[2 * i + 1] = DC_PROBE
        ref = oracle.run_box("Norm", x, 2, block_size=64, overrides=[("Norm", 6, 0.0), ("Norm", 10, 0.0), ("Norm", 28, -35.0)])
        blks = measure_blocks(ref, 64)
        print(f"\n  --- Release test: {drop_name} (n_on=9600 = blk 150) ---")
        L_peak = blks[150][1]
        print(f"    Peak at blk 150: L={L_peak:.6f}")
        # Find exact block where L first drops below L_peak - 1e-4!
        drop_blk = next((b for b in range(151, len(blks)) if blks[b][1] < L_peak - 1e-4), -1)
        print(f"    First drop at blk={drop_blk} (hold = {drop_blk - 150} blocks of 64 = {(drop_blk - 150)*64/SR*1000:.3f} ms)")
        # Print trajectory after drop_blk: L, dL/dt, and implied instantaneous tau (in dB and in power!)
        prev_L = blks[drop_blk - 1][1]
        dt = 64.0 / SR
        # Target floor L_tgt
        L_tgt = -120.0 if amp_off == 0.0 else (L_peak + 20.0 * math.log10(amp_off))
        for k in (0, 1, 2, 3, 5, 10, 20, 40, 80, 120, 160, 200, 300, 400, 500, 600):
            b = drop_blk + k
            if b >= len(blks):
                break
            L = blks[b][1]
            Lprev = blks[b - 1][1]
            dL = L - Lprev
            rate_db_s = dL / dt
            tau_db = -(L - L_tgt) / rate_db_s if abs(rate_db_s) > 1e-9 else float("inf")
            print(f"    +{k:3d} blks ({k*dt*1000:6.1f} ms): L={L:9.5f}  dL/blk={dL:+9.6f}  dL/dt={rate_db_s:+8.3f} dB/s  tau_db={tau_db:7.3f} s")

if __name__ == "__main__":
    probe_sc_hp_exact()
    probe_b1_tau_and_offset()
    probe_b1_hold_and_release()
