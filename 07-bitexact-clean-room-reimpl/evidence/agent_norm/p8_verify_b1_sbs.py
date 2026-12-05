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

def run_b1_sbs_model(xL, bs, sc_hp=1, reset_sc1_after_blk0=False, reset_sc2_after_blk0=False,
                     offset_db=-8.0, tau_ms=30.0, L_init=-18.0, sample_phase=0):
    n = len(xL)
    # Stage 1 BS.1770-4
    b1_0, b1_1, b1_2 = 1.53512485958697, -2.69169618940638, 1.19839281085285
    a1_1, a1_2 = -1.69065929318241, 0.73248077421585
    if sc_hp:
        k = math.tan(math.pi * 80.0 / SR)
        nrm = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
        b2_0, b2_1, b2_2 = nrm, -2.0 * nrm, nrm
        a2_1, a2_2 = 2.0 * (k * k - 1.0) * nrm, (1.0 - math.sqrt(2.0) * k + k * k) * nrm
    else:
        b2_0, b2_1, b2_2 = 1.0, -2.0, 1.0
        a2_1, a2_2 = -1.99004745483398, 0.99007225036621

    z1_1 = z1_2 = 0.0
    z2_1 = z2_2 = 0.0
    alpha = math.exp(-1.0 / (SR * (tau_ms / 1000.0)))
    pf = 0.0
    L_det1 = L_init
    L_blocks = []

    for pos in range(0, n, bs):
        m = min(bs, n - pos)
        if pos == bs:
            if reset_sc1_after_blk0:
                z1_1 = z1_2 = 0.0
            if reset_sc2_after_blk0:
                z2_1 = z2_2 = 0.0
        for j in range(m):
            i = pos + j
            xi = xL[i]
            t = b1_0 * xi + z1_1
            z1_1 = b1_1 * xi - a1_1 * t + z1_2
            z1_2 = b1_2 * xi - a1_2 * t
            w = b2_0 * t + z2_1
            z2_1 = b2_1 * t - a2_1 * w + z2_2
            z2_2 = b2_2 * t - a2_2 * w

            p = w * w
            pf = alpha * pf + (1.0 - alpha) * p
            if (i % 64) == sample_phase:
                Lf = 10.0 * math.log10(max(pf, 1e-18)) + offset_db
                if Lf >= L_det1:
                    L_det1 = Lf
        L_blocks.append(L_det1)
    return L_blocks

# Test 1: ZERO overrides on stock AID37_general (lookahead=3ms, param 28 = -18, sc_hp = 1)
# Check bs=64 and bs=512 on 1 kHz, 200 Hz, 12 kHz!
for freq in (1000.0, 200.0, 12000.0):
    for bs in (64, 512):
        n = 4096
        x = array.array("f", [0.0] * (2 * n))
        xL = []
        for i in range(n):
            s = math.sin(2.0 * math.pi * freq * i / SR)
            x[2 * i] = s
            x[2 * i + 1] = DC_PROBE
            xL.append(s)
        # NO OVERRIDES AT ALL!
        ref = oracle.run_box("Norm", x, 2, block_size=bs)
        # Extract oracle L per block (skip blocks where lookahead 144 zeroes R! i.e. start at i0 >= 144)
        ref_L = []
        for b in range(n // bs):
            i0 = b * bs
            if i0 + bs - 2 >= 144:
                g1 = ref[2 * (i0 + bs - 1) + 1] / DC_PROBE
                g2 = ref[2 * (i0 + bs - 2) + 1] / DC_PROBE
                u = (g1 + a1_200 * g2) / (2.0 * b0_200)
                ref_L.append((b, inv_curve(20.0 * math.log10(u))))

        print(f"\n=== STOCK AID37 (NO OVERRIDES): freq={freq:.0f} Hz, bs={bs} ===")
        for cfg_name, r1, r2 in [("no_reset", False, False), ("reset_sc1", True, False), ("reset_sc2", False, True), ("reset_both", True, True)]:
            mL = run_b1_sbs_model(xL, bs, sc_hp=1, reset_sc1_after_blk0=r1, reset_sc2_after_blk0=r2, offset_db=-8.0)
            errs = [abs(Lr - mL[b]) for b, Lr in ref_L if Lr > -17.99]
            max_e = max(errs) if errs else 0.0
            mean_e = sum(errs) / len(errs) if errs else 0.0
            print(f"  {cfg_name:12s}: max_dL={max_e:.6f} dB, mean_dL={mean_e:.6f} dB (n={len(errs)})")
            if cfg_name in ("no_reset", "reset_both") and freq == 1000.0:
                # Print first 8 active blocks
                act = [(b, Lr, mL[b], Lr - mL[b]) for b, Lr in ref_L if Lr > -17.99][:8]
                for b, Lr, Lm, d in act:
                    print(f"    blk {b:2d}: ref={Lr:9.5f} mod={Lm:9.5f} dL={d:+.6f}")
