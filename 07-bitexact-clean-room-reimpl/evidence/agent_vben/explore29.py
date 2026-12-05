import array
import cmath
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle


def elliptic_k(m):
    """Complete elliptic integral K(m) via AGM."""
    a, b = 1.0, math.sqrt(1.0 - m)
    for _ in range(30):
        a, b = 0.5 * (a + b), math.sqrt(a * b)
        if abs(a - b) < 1e-15:
            break
    return math.pi / (2.0 * a)


def ellip_sn_cn_dn(u, m):
    """Jacobi elliptic functions sn(u|m), cn(u|m), dn(u|m) for complex u via Landen descending transform."""
    # Use Landen / AGM sequence for real or complex u
    a = [1.0]
    b = [math.sqrt(1.0 - m)]
    c = [math.sqrt(m)]
    while abs(c[-1]) > 1e-15 and len(a) < 30:
        an = 0.5 * (a[-1] + b[-1])
        bn = math.sqrt(a[-1] * b[-1])
        cn_ = 0.5 * (a[-1] - b[-1])
        a.append(an)
        b.append(bn)
        c.append(cn_)
    N = len(a) - 1
    phi = (2 ** N) * a[N] * u
    for n in range(N, 0, -1):
        phi = 0.5 * (phi + cmath.asin((c[n] / a[n]) * cmath.sin(phi)))
    sn = cmath.sin(phi)
    cn = cmath.cos(phi)
    dn = cmath.sqrt(1.0 - m * sn * sn)
    return sn, cn, dn


def elliptic_lp_sos(order, rp_db, rs_db, fp_hz, sr=48000.0):
    """Standard analog elliptic LP prototype -> bilinear transform -> digital SOS (DC gain = 1)."""
    ep = math.sqrt(10.0 ** (rp_db / 10.0) - 1.0)
    es = math.sqrt(10.0 ** (rs_db / 10.0) - 1.0)
    k1 = ep / es  # selectivity in ripple domain
    K1 = elliptic_k(k1 * k1)
    K1p = elliptic_k(1.0 - k1 * k1)

    # Solve for k (m = k^2) such that K'(m)/K(m) = (1/order) * K'(k1^2)/K(k1^2) -> no, K(m)/K'(m) = ...
    # Actually degree equation: N * K(k1^2)/K'(k1^2) = K(k^2)/K'(k^2)
    target = order * (K1 / K1p)
    lo, hi = 1e-12, 1.0 - 1e-12
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        val = elliptic_k(mid) / elliptic_k(1.0 - mid)
        if val < target:
            lo = mid
        else:
            hi = mid
    m = 0.5 * (lo + hi)
    k = math.sqrt(m)
    K = elliptic_k(m)
    Kp = elliptic_k(1.0 - m)

    # v0: solve sn(j*v0 | k1^2) = j / ep  =>  -j*sn(v0 | 1-k1^2)/cn(v0 | 1-k1^2) = ...
    # Using real v0: sc(v0 | 1-k1^2) = 1/ep => binary search v0 in (0, K1p)
    vlo, vhi = 0.0, K1p * (1.0 - 1e-12)
    for _ in range(100):
        vm = 0.5 * (vlo + vhi)
        sn_v, cn_v, _ = ellip_sn_cn_dn(vm, 1.0 - k1 * k1)
        sc = (sn_v / cn_v).real
        if sc < 1.0 / ep:
            vlo = vm
        else:
            vhi = vm
    v0 = 0.5 * (vlo + vhi) * (K / (order * K1))  # scaled to (K, Kp) domain!
    # Check: v0 / Kp = (v0_1 / K1p) * (1/order)? Wait: K/(N*K1) = Kp/K1p! Yes!

    # Analog zeros and poles (normalized to wp = 1):
    # For odd order N = 2r + 1:
    #   real pole: p0 = j * sn(j*v0 | m) = -sc(v0 | 1-m)
    #   complex poles (i = 1..r): p_i = j * cd(u_i - j*v0 | m) where u_i = (2i - 1)/N * K
    #   zeros (i = 1..r): z_i = j / (k * cd(u_i | m))
    wa = math.tan(math.pi * fp_hz / sr)
    sos = []

    if order % 2 == 1:
        sn_v, cn_v, dn_v = ellip_sn_cn_dn(v0, 1.0 - m)
        p0 = -(sn_v / cn_v).real * wa  # real negative pole
        # Bilinear: H(s) = (-p0)/(s - p0), s = (1 - z^-1)/(1 + z^-1)
        # => (-p0)*(1 + z^-1) / ((1 - p0) + (-1 - p0)*z^-1)
        a0 = 1.0 - p0
        b0 = -p0 / a0
        a1 = (-1.0 - p0) / a0
        sos.append(((b0, b0, 0.0), (1.0, a1, 0.0)))

    r = order // 2
    for i in range(1, r + 1):
        u_i = (2 * i - 1) * K / order
        # cd(u) = cn(u)/dn(u)
        sn_u, cn_u, dn_u = ellip_sn_cn_dn(u_i, m)
        cd_u = (cn_u / dn_u).real
        z_im = wa / (k * cd_u)  # zeros at +-j*z_im

        # p_i = j * cd(u_i - j*v0 | m)
        # Note cd(u - jv) = cn(u-jv)/dn(u-jv)
        sn_p, cn_p, dn_p = ellip_sn_cn_dn(complex(u_i, -v0), m)
        p = 1j * (cn_p / dn_p) * wa
        if p.real > 0:
            p = complex(-p.real, p.imag)

        # Analog section: H(s) = (s^2 + z_im^2) / (s^2 - 2*Re(p)*s + |p|^2) * (|p|^2 / z_im^2)
        p2 = p.real * p.real + p.imag * p.imag
        z2 = z_im * z_im
        g_dc = p2 / z2
        # Bilinear s = (1 - z^-1)/(1 + z^-1):
        # num = g_dc * ((1 - z^-1)^2 + z2*(1 + z^-1)^2)
        # den = (1 - z^-1)^2 - 2*pr*(1 - z^-2) + p2*(1 + z^-1)^2
        a0 = 1.0 - 2.0 * p.real + p2
        a1 = (2.0 * p2 - 2.0) / a0
        a2 = (1.0 + 2.0 * p.real + p2) / a0
        b0 = g_dc * (1.0 + z2) / a0
        b1 = g_dc * (2.0 * z2 - 2.0) / a0
        b2 = b0
        sos.append(((b0, b1, b2), (1.0, a1, a2)))
    return sos


def sos_ir(sos, N=64):
    y = [1.0] + [0.0] * (N - 1)
    for (b, a) in sos:
        z1 = z2 = 0.0
        out = []
        for xi in y:
            yi = b[0] * xi + z1
            z1 = b[1] * xi - a[1] * yi + z2
            z2 = b[2] * xi - a[2] * yi
            out.append(yi)
        y = out
    return y


def main():
    target_r = [1.0, 3.115327, 6.847061, 14.086595, 26.172759, 45.046918]
    print("Target h_AI[0..5]/h_AI[0] =", target_r)
    print("\n=== Testing Elliptic LP filters (N = 5, 6, 7, 8, 9) ===")
    for N in (5, 7, 9):
        for rp in (0.5, 1.0):
            for rs in (60.0, 80.0, 90.0, 95.0, 100.0, 105.0, 110.0):
                for fp in (1950.0, 2000.0, 2050.0):
                    sos = elliptic_lp_sos(N, rp, rs, fp, 48000.0)
                    h = sos_ir(sos, 16)
                    r = [h[i] / h[0] for i in range(6)]
                    err = max(abs(a - b) / b for a, b in zip(r, target_r))
                    if err < 0.08:
                        print(f"  N={N} rp={rp:3.1f} rs={rs:5.1f} fp={fp:6.1f}: h0*6={h[0]*6:.6e} err={err*100:.3f}% r={[round(x,4) for x in r]}")

    # Fine search around N=7, rp=1.0!
    print("\n=== Fine search for N=7 elliptic ===")
    best = (1e9, None)
    for rp in [0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1]:
        for rs in range(85, 116):
            for fp in range(1950, 2055, 5):
                sos = elliptic_lp_sos(7, rp, float(rs), float(fp), 48000.0)
                h = sos_ir(sos, 16)
                r = [h[i] / h[0] for i in range(6)]
                err = max(abs(a - b) / b for a, b in zip(r, target_r))
                if err < best[0]:
                    best = (err, (rp, rs, fp, h[0] * 6.0, r))
    print(f"  Best N=7: err={best[0]*100:.5f}% params=(rp={best[1][0]}, rs={best[1][1]}, fp={best[1][2]}) h0*6={best[1][3]:.7e}")
    print(f"    r      = {[round(x, 6) for x in best[1][4]]}")
    print(f"    target = {target_r}")


if __name__ == "__main__":
    main()
