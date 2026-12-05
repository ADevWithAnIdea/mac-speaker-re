import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def measure_band_gains(x, ov, st=8192, L=3200, fs=48000.0):
    # Add tiny -70dB probe tones at all 5 band centers (150, 450, 600, 900, 1950 Hz) ONLY if not already driven
    N = len(x) // 4
    r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov)
    gs = []
    for fp in (150.0, 450.0, 600.0, 900.0, 1950.0):
        in_re = sum(x[i*4] * math.cos(2*math.pi*fp*i/fs) for i in range(st, st+L))
        in_im = sum(x[i*4] * math.sin(2*math.pi*fp*i/fs) for i in range(st, st+L))
        ou_re = sum(r[(i+352)*4] * math.cos(2*math.pi*fp*i/fs) for i in range(st, st+L))
        ou_im = sum(r[(i+352)*4] * math.sin(2*math.pi*fp*i/fs) for i in range(st, st+L))
        gs.append(math.hypot(ou_re, ou_im) / math.hypot(in_re, in_im))
    return gs

def main():
    fs = 48000.0
    N = 16384
    ov_pk = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048590, 0.0),
    ]

    print("=== 1. PeakOnly 2-tone (450 Hz + 900 Hz) band gain allocation ===")
    # Use cosine (0 phase) so peaks align at t=0: a1*cos(450) + a2*cos(900) has peak = a1 + a2!
    for a1, a2 in [(0.7, 0.7), (1.0, 1.0), (0.9, 0.5), (0.5, 0.9), (1.2, 0.3), (0.3, 1.2), (0.8, 0.4), (0.4, 0.8)]:
        x = array.array("f", [0.0] * (N * 4))
        for i in range(N):
            s = a1 * math.cos(2*math.pi*450*i/fs) + a2 * math.cos(2*math.pi*900*i/fs)
            for fp in (150.0, 600.0, 1950.0):
                s += 1e-4 * math.cos(2*math.pi*fp*i/fs)
            x[i*4] = s
        gs = measure_band_gains(x, ov_pk)
        pk_out = a1 * gs[1] + a2 * gs[3]
        print(f"  a1(450)={a1:.2f}, a2(900)={a2:.2f} (sum={a1+a2:.2f}): g=[{', '.join(f'{g:.5f}' for g in gs)}] | g1*a1+g3*a2={pk_out:.5f}")

    print("\n=== 2. PeakOnly 2-tone (150 Hz + 1950 Hz) band gain allocation (Band 0 vs Band 4) ===")
    for a0, a4 in [(0.7, 0.7), (0.9, 0.5), (0.5, 0.9), (1.2, 0.3), (0.3, 1.2)]:
        x = array.array("f", [0.0] * (N * 4))
        for i in range(N):
            s = a0 * math.cos(2*math.pi*150*i/fs) + a4 * math.cos(2*math.pi*1950*i/fs)
            for fp in (450.0, 600.0, 900.0):
                s += 1e-4 * math.cos(2*math.pi*fp*i/fs)
            x[i*4] = s
        gs = measure_band_gains(x, ov_pk)
        print(f"  a0(150)={a0:.2f}, a4(1950)={a4:.2f} (sum={a0+a4:.2f}): g=[{', '.join(f'{g:.5f}' for g in gs)}] | g0*a0+g4*a4={a0*gs[0]+a4*gs[4]:.5f}")

    print("\n=== 3. Exact chunk trigger cutoff t0 between 2100 and 2200 (PeakOnly impulse amp=2.0) ===")
    Ni = 4096
    for t0 in (2100, 2111, 2112, 2143, 2144, 2175, 2176, 2177, 2200):
        x_nyq = array.array("f", [0.0] * (Ni * 4))
        x_imp = array.array("f", [0.0] * (Ni * 4))
        for i in range(Ni):
            x_nyq[i*4] = 0.001 * (1.0 if (i % 2 == 0) else -1.0)
        x_nyq[t0 * 4] += 2.0
        x_imp[t0 * 4] = 2.0
        r_pk = oracle.run_box("LSM", x_nyq, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
        r_imp = oracle.run_box("LSM", x_imp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
        g4s = [(r_pk[i*4] - r_imp[i*4]) / (0.001 * (1.0 if ((i-352)%2==0) else -1.0)) for i in range(Ni)]
        t_start = next(i for i in range(1500, Ni) if g4s[i] < 0.99999)
        print(f"  t0={t0:4d} (off={t0%256:3d}): out_start={t_start:4d} (t0+352-out_start={t0+352-t_start:3d})")

    print("\n=== 4. Check VelOnly impulse (amp=2.0) exact velocity contribution of each band b=0..4 ===")
    # Compute unit impulse velocity v(t), decompose into 5 bands using our 320-tap band kernels, and print v_b at peak!
    params = oracle.get_box_params("AID37_general", "LSM")
    def pval(pid): return float(params[pid].get("val", params[pid].get("cur")))
    rdc = pval(12289); bl = pval(12292); mms = pval(12293)*1e-3; rms = pval(12294); kms = pval(12295)
    vfs = pval(1058816); vlim0 = pval(1058825)
    g0 = bl / (rdc * mms); d1 = (rms + bl*bl/rdc) / mms; w0_sq = kms / mms
    K = 2.0 * fs; K2 = K*K; a0 = K2 + d1*K + w0_sq
    b0 = g0*K/a0; b2 = -b0; a1 = 2*(w0_sq-K2)/a0; a2 = (K2-d1*K+w0_sq)/a0
    v = [0.0] * 1024
    z1 = z2 = 0.0
    for i in range(1024):
        vi = (2.0 * vfs) if i == 512 else 0.0
        y = b0 * vi + z1; z1 = -a1 * y + z2; z2 = b2 * vi - a2 * y
        v[i] = y
    # Build the 5 band kernels W_0..W_4 (320-pt IDFT)
    ks = [1, 3, 4, 6, 13]
    W = [[0.0]*161 for _ in range(5)]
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
    hb = []
    for b in range(5):
        h = []
        for lag in range(-160, 161):
            s = W[b][0] + W[b][160]*math.cos(math.pi*lag) + sum(2.0*W[b][k]*math.cos(2*math.pi*k*lag/320.0) for k in range(1, 160))
            h.append(s / 320.0)
        hb.append(h)
    # Convolve v with each hb around peak (i = 513)
    vb = [[sum(hb[b][lag+160]*v[t-lag] for lag in range(-159, 160)) for t in range(400, 650)] for b in range(5)]
    pks_b = [max(abs(x) for x in vb[b]) for b in range(5)]
    at_pk = [vb[b][513-400] for b in range(5)]
    e_b = [math.sqrt(sum(x*x for x in vb[b])) for b in range(5)]
    print(f"  v_total peak at 513 = {v[513]:.6f} (Vlim0 = {vlim0:.6f})")
    print("  per-band peak |v_b| :", [round(x, 6) for x in pks_b])
    print("  per-band v_b[t_pk]  :", [round(x, 6) for x in at_pk], "sum=", round(sum(at_pk), 6))
    print("  per-band L2 norm    :", [round(x, 6) for x in e_b])
    print("  measured g_b (p25)  : [1.0000, 0.5566, 0.4395, 0.6677, 0.1861]")
    print("  measured sum(g_b*v_b[t_pk]):", round(sum(g*c for g, c in zip([1.0, 0.5566, 0.4395, 0.6677, 0.1861], at_pk)), 6))
    # Also check peak of sum_b g_b * v_b[t] across ALL t!
    v_lim_out = [sum(g*vb[b][idx] for b, g in enumerate([1.0, 0.5566, 0.4395, 0.6677, 0.1861])) for idx in range(250)]
    print("  max_t |sum_b g_b*v_b[t]|   :", round(max(abs(x) for x in v_lim_out), 6))

if __name__ == "__main__":
    main()
