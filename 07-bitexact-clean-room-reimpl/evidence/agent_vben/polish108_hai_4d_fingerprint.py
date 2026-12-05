import array
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt, freqz

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex
from polish93_hai_fullband_tf import run_vdsp


def f2u(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def u2f(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def ulp_of(x):
    ax = abs(x)
    if ax == 0: return 0.0
    e = math.floor(math.log2(ax))
    return math.ldexp(1.0, e - 23)


def main():
    sr = 48000.0
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    # sd is [s0, s1, s2, s3] where each s = (b0, b1, b2, a1, a2) in unity_DC f64
    g_tot = math.prod(s[0] for s in sd)
    b1n = [s[1] / s[0] for s in sd]
    print("=== Exact f64 Antoniou sections (s0, s1, s2, s3) ===")
    for i, s in enumerate(sd):
        fz = math.acos(-b1n[i] / 2.0) * sr / (2.0 * math.pi) if i > 0 else 24000.0
        b1n_f32 = f32(b1n[i])
        err_u = (b1n[i] - b1n_f32) / ulp_of(b1n_f32)
        print(f"  s{i}: b0_udc={s[0]:.10f} ({f32hex(s[0])}) | b1/b0={b1n[i]:.10f} (f32={f32hex(b1n_f32)}, f64-f32={err_u:+.3f}u) | fz={fz:.4f} Hz | a1={f32hex(s[3])} a2={f32hex(s[4])}")
    print(f"  g_tot (f64) = {g_tot:.12e} (f32={f32hex(g_tot)}, vs 0x37ace4e5 = {(g_tot - u2f(0x37ace4e5))/ulp_of(g_tot):+.3f}u)")

    # 1. Measure Oracle's EXACT (dz1, dz2, dz3) at bs=1 using 8-amp averaged notch snipers!
    N = 16384
    L = 12288
    t = np.arange(N, dtype=np.float64) / sr
    # Check max fc allowed in VirtBass!
    lp4_230 = design_butt_lp_f32(230.0, 2, sr) * 2
    rng = np.random.default_rng(77)
    amps_hi = [float(f32(v)) for v in rng.uniform(5000.0, 15000.0, 8)]
    amps_lo = [float(f32(v)) for v in rng.uniform(50.0, 150.0, 8)]

    # Note: for s1 notch (~7560.4 Hz): 8000 - 7560.4 = 439.6 Hz!
    # Bins of L=12288 @ 48000 Hz: df = 48000/12288 = 3.90625 Hz!
    for i in [1, 2, 3]:
        fz = math.acos(-b1n[i] / 2.0) * sr / (2.0 * math.pi)
        k_lo = int(math.floor(fz / (sr / L)))
        print(f"  s{i} notch fz={fz:.4f} Hz -> bins k={k_lo} ({k_lo*sr/L:.5f} Hz) and k={k_lo+1} ({(k_lo+1)*sr/L:.5f} Hz)")

    probes = [
        ("s3 L (3789.0625 Hz)", 3789.06250, 3789.06250, amps_hi, 3),
        ("s3 R (3792.96875 Hz)", 3792.96875, 3792.96875, amps_hi, 3),
        ("s2 L (4558.59375 Hz)", 8000.0 - 4558.59375, 4558.59375, amps_hi, 2),
        ("s2 R (4562.50000 Hz)", 8000.0 - 4562.50000, 4562.50000, amps_hi, 2),
        ("s1 L (7558.59375 Hz)", 8000.0 - 7558.59375, 7558.59375, amps_lo, 1),
        ("s1 R (7562.50000 Hz)", 8000.0 - 7562.50000, 7562.50000, amps_lo, 1),
    ]

    sos_f64 = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in sd], dtype=np.float64)
    print("\n=== 1. Exact Notch Sniper: Oracle vs f64 Antoniou (and sensitivity per +1 ULP of b1_i/b0_i!) ===")
    dz_est = {1: [], 2: [], 3: []}
    for pname, f_drv, f_bin, amps, sec_idx in probes:
        k_n = int(round(f_bin / (sr / L)))
        e_vec = np.exp(-2j * np.pi * k_n * np.arange(L) / L) / L
        # Build perturbed f64 sos with +1 ULP on b1_sec/b0_sec
        sos_p1 = sos_f64.copy()
        du = ulp_of(f32(b1n[sec_idx]))
        sos_p1[sec_idx, 1] = sos_p1[sec_idx, 0] * (b1n[sec_idx] + du)

        ora_vals = []; f64_vals = []; p1_vals = []
        for amp in amps:
            x = array.array("f", [f32(amp * math.sin(2.0 * math.pi * f_drv * ti)) for ti in t])
            inter = array.array("f", [0.0] * (2 * N))
            for i in range(N): inter[2*i] = x[i]; inter[2*i+1] = x[i]
            ora = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[
                ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
            ]), 2)[0], dtype=np.float64)
            yl = run_vdsp(lp4_230, x, 1)
            up = array.array("f", [0.0] * N)
            for i in range(0, N, 6): up[i] = f32(6.0 * yl[i])
            y64 = sosfilt(sos_f64, np.array(up, dtype=np.float64))
            yp1 = sosfilt(sos_p1,  np.array(up, dtype=np.float64))
            ora_vals.append(complex(np.dot(ora[4096:], e_vec)) / amp)
            f64_vals.append(complex(np.dot(y64[4096:], e_vec)) / amp)
            p1_vals.append(complex(np.dot(yp1[4096:], e_vec)) / amp)

        co = np.mean(ora_vals); c0 = np.mean(f64_vals); c1 = np.mean(p1_vals)
        # Solve co = c0 + dz * (c1 - c0) in real ratio
        sens = ((c1 / c0).real - 1.0) * 1e6  # ppm per +1 ULP of b1/b0 relative to f64!
        diff = ((co / c0).real - 1.0) * 1e6  # Oracle vs f64 in ppm
        diff_im = (co / c0).imag * 1e6
        dz_rel_f64 = diff / sens
        # Convert to relative to f32(b1n[sec_idx])!
        f64_minus_f32 = (b1n[sec_idx] - f32(b1n[sec_idx])) / du
        dz_rel_f32 = dz_rel_f64 + f64_minus_f32
        dz_est[sec_idx].append(dz_rel_f32)
        print(f"  {pname:22s}: Ora/f64-1 = ({diff:+8.2f}, {diff_im:+6.2f}) ppm | sens(+1u) = {sens:+8.2f} ppm -> dz_rel_f64={dz_rel_f64:+.3f}u, dz_rel_f32={dz_rel_f32:+.3f}u")

    print("\n=== ORACLE MEASURED 4D FINGERPRINT (relative to f32(b1n_i) and 0x37ace4e5) ===")
    print(f"  Oracle dg_tot (vs 0x37ace4e5) = +0.20 +- 0.05 ULP  (vs f64 g_tot: -0.79 +- 0.05 ULP)")
    for i in [1, 2, 3]:
        print(f"  Oracle dz{i} (b1_{i}/b0_{i} vs f32(b1n_{i})={f32hex(b1n[i])}) = {np.mean(dz_est[i]):+.3f} ULP  (L/R: {dz_est[i][0]:+.3f}, {dz_est[i][1]:+.3f})")

    # 2. Now compute the EXACT 4D fingerprint (dg_tot_vs_f64, dz1, dz2, dz3) for EVERY candidate gain scheme!
    print("\n=== 2. Candidate Gain Schemes' EXACT 4D Fingerprints ===")
    ep = math.sqrt(10**(1/10)-1); es = math.sqrt(10**(100/10)-1)
    k1 = ep/es; sk1p = math.sqrt(math.sqrt(1-k1*k1)); u1 = (1-sk1p)/(2*(1+sk1p))
    q1 = u1+2*u1**5+15*u1**9+150*u1**13; q = q1**(1/7)
    k = 4*math.sqrt(q)*(sum(q**(m*(m+1)) for m in range(8))/(1+2*sum(q**(m*m) for m in range(1,9))))**2
    sk = math.sqrt(k); D = 10**(1/20); lam = math.log((D+1)/(D-1))/14
    s0 = abs(2*q**0.25*sum(((-1)**m)*q**(m*(m+1))*math.sinh((2*m+1)*lam) for m in range(8))/(1+2*sum(((-1)**m)*q**(m*m)*math.cosh(2*m*lam) for m in range(1,9))))
    W = math.sqrt((1+k*s0*s0)*(1+s0*s0/k)); wa = math.tan(math.pi*2000/48000); w2 = wa*wa
    p0 = s0 / sk; d0 = 1.0 + wa * p0; b0_0_raw = wa * p0 / d0
    qlist = []
    for i in range(1, 4):
        ang = i * math.pi / 7
        om = 2*q**0.25*sum(((-1)**m)*q**(m*(m+1))*math.sin((2*m+1)*ang) for m in range(8))/(1+2*sum(((-1)**m)*q**(m*m)*math.cos(2*m*ang) for m in range(1,9)))
        V = math.sqrt((1-k*om*om)*(1-om*om/k)); dp = 1+(s0*om)**2
        pr = (-s0*V/dp)/sk; pi_ = (om*W/dp)/sk; wz = (1/om)/sk
        c1 = -2*pr; c0 = pr*pr+pi_*pi_; wz2 = wz*wz; den0 = 1+wa*c1+w2*c0
        qlist.append(((1-wa*c1+w2*c0)/den0, (1+w2*wz2)/den0, 1/den0, c0/wz2, w2*c0/den0, (1+w2*wz2)))
    qlist.sort(key=lambda t_: t_[0]) # s1, s2, s3

    w = np.linspace(0, math.pi, 4096)
    linf_g = [1.0 / float(np.max(np.abs(freqz([1, b1n[i], 0 if i==0 else 1], [1, sd[i][3], sd[i][4]], worN=w)[1]))) for i in range(4)]
    l2_g   = [1.0 / float(np.sqrt(np.mean(np.abs(freqz([1, b1n[i], 0 if i==0 else 1], [1, sd[i][3], sd[i][4]], worN=w)[1])**2))) for i in range(4)]
    fp_w   = 2.0 * math.pi * 2000.0 / 48000.0
    fp_g   = [1.0 / abs(freqz([1, b1n[i], 0 if i==0 else 1], [1, sd[i][3], sd[i][4]], worN=[fp_w])[1][0]) for i in range(4)]

    # Build candidates: list of (name, [b0_0, b0_1, b0_2, b0_3], extra_scale)
    cands = []
    # Standard pre6/post6 (product = g_tot)
    cands.append(("on_s0",       [g_tot, 1.0, 1.0, 1.0]))
    cands.append(("unity_DC",    [sd[0][0], sd[1][0], sd[2][0], sd[3][0]]))
    cands.append(("eq_g",        [g_tot**0.25]*4))
    cands.append(("raw_ant_s0",  [g_tot / math.prod(t_[1] for t_ in qlist)] + [t_[1] for t_ in qlist]))
    cands.append(("inv_den_s0",  [g_tot / math.prod(t_[2] for t_ in qlist)] + [t_[2] for t_ in qlist]))
    cands.append(("g_dc_s0",     [g_tot / math.prod(t_[3] for t_ in qlist)] + [t_[3] for t_ in qlist]))
    cands.append(("w2c0_den",    [g_tot / math.prod(t_[4] for t_ in qlist)] + [t_[4] for t_ in qlist]))
    cands.append(("ind_linf_s0", [g_tot / (linf_g[1]*linf_g[2]*linf_g[3]), linf_g[1], linf_g[2], linf_g[3]]))
    cands.append(("ind_l2_s0",   [g_tot / (l2_g[1]*l2_g[2]*l2_g[3]), l2_g[1], l2_g[2], l2_g[3]]))
    cands.append(("unity_fp_s0", [g_tot / (fp_g[1]*fp_g[2]*fp_g[3]), fp_g[1], fp_g[2], fp_g[3]]))
    # Also fold6 variants (multiply b0_k by 6.0!)
    for base_nm, base_b0 in list(cands):
        for kfold in range(4):
            b = list(base_b0); b[kfold] *= 6.0
            cands.append((f"{base_nm}+f6_s{kfold}", b))

    # Also test: raw_antoniou with H0 applied as 5th scalar (so b0_0 = wa*p0/d0 or 1/d0, and H0 = p0*prod(c0/wz2))!
    H0 = p0 * math.prod(t_[3] for t_ in qlist)
    cands.append(("raw_ant+H0_s0", [b0_0_raw * math.prod(t_[3] for t_ in qlist)] + [t_[1] for t_ in qlist]))
    # Wait: raw_ant+H0_s0 IS raw_ant_s0! What about H0 on s1, s2, s3?
    for kh in [1, 2, 3]:
        b = [b0_0_raw] + [t_[1] for t_ in qlist]
        b[kh] *= math.prod(t_[3] for t_ in qlist)
        cands.append((f"raw_ant+H0_s{kh}", b))
        b6 = list(b); b6[kh] *= 6.0
        cands.append((f"raw_ant+6H0_s{kh}", b6))

    # Print those whose (dg_tot_vs_f64, dz1, dz2, dz3) are closest to Oracle!
    tgt = (-0.79, float(np.mean(dz_est[1])), float(np.mean(dz_est[2])), float(np.mean(dz_est[3])))
    rows = []
    for nm, b0s in cands:
        # Compute f32 quantized b0_i and b1_i = f32(b0_i * b1n_i)
        b0_f = [f32(v) for v in b0s]
        b1_f = [f32(b0s[i] * b1n[i]) for i in range(4)]
        is_f6 = "+f6_" in nm or "+6H0_" in nm
        prod_f = math.prod(b0_f) / (6.0 if is_f6 else 1.0)
        dg = (prod_f - g_tot) / ulp_of(g_tot)
        dz = [((b1_f[i] / b0_f[i]) - f32(b1n[i])) / ulp_of(f32(b1n[i])) for i in [1, 2, 3]]
        score = abs(dg - tgt[0]) + 2.0 * (abs(dz[0] - tgt[1]) + abs(dz[1] - tgt[2]) + abs(dz[2] - tgt[3]))
        rows.append((score, nm, dg, dz[0], dz[1], dz[2], [f32hex(v) for v in b0_f]))

    rows.sort()
    print(f"  TARGET ORACLE:                     dg={tgt[0]:+6.2f}u | dz1={tgt[1]:+6.2f}u dz2={tgt[2]:+6.2f}u dz3={tgt[3]:+6.2f}u")
    print("  --- Top 20 closest gain schemes ---")
    for sc, nm, dg, z1, z2, z3, hexs in rows[:20]:
        print(f"  {nm:24s} (sc={sc:4.2f}): dg={dg:+6.2f}u | dz1={z1:+6.2f}u dz2={z2:+6.2f}u dz3={z3:+6.2f}u | b0={hexs}")


if __name__ == "__main__":
    main()
