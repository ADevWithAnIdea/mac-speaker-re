import array
import concurrent.futures
import itertools
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import freqz

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex


def cross_m(P):
    pm = P / math.ldexp(1.0, math.floor(math.log2(P)))
    return 2.0 / pm


def sawtooth_theory(ms, cliffs):
    tot = np.zeros_like(ms, dtype=np.float64)
    for c in cliffs:
        u = np.where(ms < c, 2.0 * ms / c, ms / c)
        tot += 1.0 / (u * u)
    return tot


def main():
    sr = 48000.0
    lp4_60 = design_butt_lp_f32(60.0, 2, sr) * 2
    b0_60 = lp4_60[0][0]
    print(f"b0_lp(60) = {b0_60:.10e} ({f32hex(b0_60)}) | cross_m(b0_60)={cross_m(b0_60):.5f} | cross_m(1/b0_60)={cross_m(1.0/b0_60):.5f}")

    # Load polish113_data.npz (3072 samples at fc=60, p3=4)
    d = np.load(SCRATCH / "polish113_data.npz")
    yl0_60 = d["yl0"]; o0_60 = d["o0"]; v_ora = d["v_ora"]; m_bin = d["m_bin"]

    # 1. Check ALL candidate H_AI gain schemes x ALL 24 perms x {pre6, post6, fold6_0..3} against v_ora!
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    b1n = [s[1] / s[0] for s in sd]

    ep = math.sqrt(10**(1/10)-1); es = math.sqrt(10**(100/10)-1)
    k1 = ep/es; sk1p = math.sqrt(math.sqrt(1-k1*k1)); u1 = (1-sk1p)/(2*(1+sk1p))
    q1 = u1+2*u1**5+15*u1**9+150*u1**13; q = q1**(1/7)
    k = 4*math.sqrt(q)*(sum(q**(m*(m+1)) for m in range(8))/(1+2*sum(q**(m*m) for m in range(1,9))))**2
    sk = math.sqrt(k); D = 10**(1/20); lam = math.log((D+1)/(D-1))/14
    s0 = abs(2*q**0.25*sum(((-1)**m)*q**(m*(m+1))*math.sinh((2*m+1)*lam) for m in range(8))/(1+2*sum(((-1)**m)*q**(m*m)*math.cosh(2*m*lam) for m in range(1,9))))
    W = math.sqrt((1+k*s0*s0)*(1+s0*s0/k)); wa = math.tan(math.pi*2000/48000); w2 = wa*wa
    p0 = s0/sk; d0 = 1+wa*p0
    qlist = []
    for i in range(1, 4):
        ang = i * math.pi / 7
        om = 2*q**0.25*sum(((-1)**m)*q**(m*(m+1))*math.sin((2*m+1)*ang) for m in range(8))/(1+2*sum(((-1)**m)*q**(m*m)*math.cos(2*m*ang) for m in range(1,9)))
        V = math.sqrt((1-k*om*om)*(1-om*om/k)); dp = 1+(s0*om)**2
        pr = (-s0*V/dp)/sk; pi_ = (om*W/dp)/sk; wz = (1/om)/sk
        c1 = -2*pr; c0 = pr*pr+pi_*pi_; wz2 = wz*wz; den0 = 1+wa*c1+w2*c0
        qlist.append(((1-wa*c1+w2*c0)/den0, (1+w2*wz2)/den0, 1/den0, c0/wz2, w2*c0/den0))
    qlist.sort(key=lambda t_: t_[0])

    w = np.linspace(0, math.pi, 4096)
    linf_g = [1.0 / float(np.max(np.abs(freqz([1, b1n[i], 0 if i==0 else 1], [1, sd[i][3], sd[i][4]], worN=w)[1]))) for i in range(4)]
    l2_g   = [1.0 / float(np.sqrt(np.mean(np.abs(freqz([1, b1n[i], 0 if i==0 else 1], [1, sd[i][3], sd[i][4]], worN=w)[1])**2))) for i in range(4)]
    fp_w   = 2.0 * math.pi * 2000.0 / 48000.0
    fp_g   = [1.0 / abs(freqz([1, b1n[i], 0 if i==0 else 1], [1, sd[i][3], sd[i][4]], worN=[fp_w])[1][0]) for i in range(4)]

    base_schemes = {
        "unity_DC":   [sd[0][0], sd[1][0], sd[2][0], sd[3][0]],
        "eq_g":       [g_tot**0.25]*4,
        "eq_g6":      [(6*g_tot)**0.25]*4,
        "raw_ant":    [g_tot / math.prod(t_[1] for t_ in qlist)] + [t_[1] for t_ in qlist],
        "inv_den":    [g_tot / math.prod(t_[2] for t_ in qlist)] + [t_[2] for t_ in qlist],
        "g_dc":       [g_tot / math.prod(t_[3] for t_ in qlist)] + [t_[3] for t_ in qlist],
        "w2c0_den":   [g_tot / math.prod(t_[4] for t_ in qlist)] + [t_[4] for t_ in qlist],
        "ind_linf":   [g_tot / (linf_g[1]*linf_g[2]*linf_g[3]), linf_g[1], linf_g[2], linf_g[3]],
        "ind_l2":     [g_tot / (l2_g[1]*l2_g[2]*l2_g[3]), l2_g[1], l2_g[2], l2_g[3]],
        "unity_fp":   [g_tot / (fp_g[1]*fp_g[2]*fp_g[3]), fp_g[1], fp_g[2], fp_g[3]],
        # Also 3-non-pow2 schemes (one section has b0=1.0, plus pre6 or post6 -> K=4!)
        "s0_1_raw":   [1.0, g_tot/(qlist[1][1]*qlist[2][1]), qlist[1][1], qlist[2][1]],
        "udc_s0_1":   [1.0, g_tot/(sd[2][0]*sd[3][0]), sd[2][0], sd[3][0]],
        "eq3_s0_1":   [1.0, g_tot**(1/3), g_tot**(1/3), g_tot**(1/3)],
    }

    rows = []
    for sname, b0s in base_schemes.items():
        for perm in itertools.permutations([0, 1, 2, 3]):
            ordered = [b0s[i] for i in perm]
            variants = []
            if sname == "eq_g6":
                variants.append(("fold_eq6", ordered))
            else:
                variants.append(("pre6",  [6.0] + ordered))
                variants.append(("post6", ordered + [6.0]))
                for kf in range(4):
                    o2 = list(ordered); o2[kf] *= 6.0
                    variants.append((f"f6_p{kf}", o2))
            for vname, cs in variants:
                # Filter out power-of-2 multipliers (exact in float32!)
                cliffs = []
                P = 1.0
                for c in cs:
                    P *= c
                    # Check if c is exact power of 2
                    m_c = c / math.ldexp(1.0, math.floor(math.log2(c)))
                    if abs(m_c - 1.0) > 1e-7:
                        cliffs.append(cross_m(P))
                pred = sawtooth_theory(m_bin, cliffs)
                mse = float(np.mean((pred - v_ora)**2))
                corr = float(np.corrcoef(pred, v_ora)[0, 1])
                rows.append((mse, corr, sname, vname, perm, len(cliffs), [round(x, 4) for x in cliffs]))

    rows.sort()
    print("\n=== Top 20 Sawtooth Matches across ALL schemes x 24 perms x {pre6, post6, fold6} ===")
    for mse, corr, sn, vn, perm, K, cl in rows[:20]:
        print(f"  MSE={mse:.4f} corr={corr:+.4f} K={K} | {sn:10s} {vn:8s} perm={perm} | cliffs={cl}")

    # 2. IMMEDIATELY CHECK fc=230, p3=4 (2048 samples in parallel -> ~7 sec) to prove ALL cliffs are fc-INDEPENDENT!
    print("\n=== 2. Verify Sawtooth Cliffs at fc=230, p3=4 (1536 samples, 64 bins x 24) ===")
    lp4_230 = design_butt_lp_f32(230.0, 2, sr) * 2
    b0_230 = lp4_230[0][0]
    b0_230_2 = float(b0_230) * float(b0_230)
    print(f"  b0_lp(230) = {b0_230:.10e} ({f32hex(b0_230)}) | cross_m(b0_230)={cross_m(b0_230):.5f}")
    e230 = math.floor(math.log2(b0_230_2))
    y_lo230 = math.ldexp(1.0, e230)

    n_bins = 64; per_bin = 24
    rng = np.random.default_rng(98765)
    amps230 = []; yl0_230 = []
    for b in range(n_bins):
        ms = rng.uniform(1.0 + b/n_bins, 1.0 + (b+1)/n_bins, per_bin)
        for m in ms:
            a = f32(m * y_lo230 / b0_230_2)
            yl0 = f32(f32(a * b0_230) * b0_230)
            amps230.append(a); yl0_230.append(yl0)

    def eval_230(amps):
        res = []
        for a in amps:
            inter = array.array("f", [0.0] * 16); inter[0] = a; inter[1] = a
            res.append(oracle.run_box("VirtBass", inter, block_size=1, overrides=[
                ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
            ])[0])
        return res

    n_w = 12
    chunks = [amps230[i::n_w] for i in range(n_w)]
    rc = [None] * n_w
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_w) as ex:
        futs = {ex.submit(eval_230, ch): idx for idx, ch in enumerate(chunks)}
        for fut in concurrent.futures.as_completed(futs):
            rc[futs[fut]] = fut.result()
    o0_230 = [0.0] * len(amps230)
    for w_i, r in enumerate(rc):
        for j, val in enumerate(r): o0_230[w_i + j * n_w] = val

    rat230 = np.array([o / y for o, y in zip(o0_230, yl0_230)], dtype=np.float64)
    g6_230 = float(np.mean(rat230))
    err230 = ((rat230 / g6_230) - 1.0) * (1 << 23)
    v_230 = np.array([12.0 * float(np.var(err230[b*per_bin:(b+1)*per_bin])) for b in range(n_bins)])
    print(f"  fc=230: mean(12*Var)={np.mean(v_230):.4f} -> K_est={2*np.mean(v_230):.3f}")
    print(f"  corr(V_ora(fc=60), V_ora(fc=230)) = {np.corrcoef(v_ora, v_230)[0,1]:+.4f}")

    # Average v_60 and v_230 (4608 samples!) and refit K=4 cliffs!
    v_avg = (2.0 * v_ora + v_230) / 3.0
    c_out = cross_m(g6_230)
    s_out = sawtooth_theory(m_bin, [c_out])
    target3 = v_avg - s_out
    g3 = np.linspace(1.01, 1.99, 50)
    S3 = np.array([sawtooth_theory(m_bin, [c]) for c in g3])
    best4 = (1e9, None)
    for i in range(len(g3)):
        for j in range(i, len(g3)):
            rem = target3 - S3[i] - S3[j]
            mses = np.mean((S3[j:] - rem[None, :])**2, axis=1)
            k = int(np.argmin(mses))
            if mses[k] < best4[0]:
                best4 = (float(mses[k]), (float(g3[i]), float(g3[j]), float(g3[j+k])))
    print(f"  4608-avg K=4 fit: MSE={best4[0]:.4f}, cliffs=[{best4[1][0]:.4f}, {best4[1][1]:.4f}, {best4[1][2]:.4f}, {c_out:.4f}]")
    print(f"  4608-avg K=4 P_j: [{2/best4[1][0]:.5f}, {2/best4[1][1]:.5f}, {2/best4[1][2]:.5f}, {2/c_out:.5f}]")
    np.savez(SCRATCH / "polish114_data230.npz", yl0=np.array(yl0_230, dtype=np.float32), o0=np.array(o0_230, dtype=np.float32), v_230=v_230)


if __name__ == "__main__":
    main()
