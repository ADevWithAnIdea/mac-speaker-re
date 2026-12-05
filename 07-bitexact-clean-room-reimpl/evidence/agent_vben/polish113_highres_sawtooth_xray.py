import array
import concurrent.futures
import itertools
import math
import struct
import sys
import time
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
    # Theoretical 12 * Var_rel(m) = sum_j 1 / mant(m * (2 / cliff_j))^2
    # Wait: if y*P crosses 2^k at m = cliff, then mant(m * P) = (2 * m / cliff) if m < cliff else (m / cliff)
    tot = np.zeros_like(ms, dtype=np.float64)
    for c in cliffs:
        u = np.where(ms < c, 2.0 * ms / c, ms / c)
        tot += 1.0 / (u * u)
    return tot


def eval_batch(args):
    amps = args
    out = []
    for a in amps:
        inter = array.array("f", [0.0] * 16); inter[0] = a; inter[1] = a
        o0 = oracle.run_box("VirtBass", inter, block_size=1, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 60.0), ("VirtBass", 3, 4.0)
        ])[0]
        out.append(o0)
    return out


def main():
    t0 = time.time()
    sr = 48000.0
    lp4 = design_butt_lp_f32(60.0, 2, sr) * 2
    b0_lp = lp4[0][0]
    b0_lp2 = float(b0_lp) * float(b0_lp)
    e_base = math.floor(math.log2(b0_lp2))
    y_lo = math.ldexp(1.0, e_base)

    n_bins = 64
    per_bin = 48  # 3072 calls across 12 threads -> ~3-4 sec!
    rng = np.random.default_rng(202612)

    all_amps = []
    all_yl0 = []
    all_bin = []
    for b in range(n_bins):
        m0 = 1.0 + b / n_bins
        m1 = 1.0 + (b + 1) / n_bins
        ms = rng.uniform(m0, m1, per_bin)
        for m in ms:
            a = f32(m * y_lo / b0_lp2)
            yl0 = f32(f32(a * b0_lp) * b0_lp)
            all_amps.append(a); all_yl0.append(yl0); all_bin.append(b)

    # Split into 12 chunks and run in parallel
    n_workers = 12
    chunks = [all_amps[i::n_workers] for i in range(n_workers)]
    res_chunks = [None] * n_workers
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(eval_batch, ch): idx for idx, ch in enumerate(chunks)}
        for fut in concurrent.futures.as_completed(futs):
            res_chunks[futs[fut]] = fut.result()

    all_o0 = [0.0] * len(all_amps)
    for w_idx, rc in enumerate(res_chunks):
        for j, val in enumerate(rc):
            all_o0[w_idx + j * n_workers] = val

    print(f"Collected {len(all_amps)} oracle samples in {time.time()-t0:.2f}s")

    # Compute exact g6_ora from mean(o0 / yl0)
    ratios = np.array([o / y for o, y in zip(all_o0, all_yl0)], dtype=np.float64)
    g6_ora = float(np.mean(ratios))
    print(f"g6_ora = {g6_ora:.12e} -> h0_ora = {g6_ora/6.0:.12e} (vs 0x37ace4e5 = {(g6_ora/6.0 - struct.unpack('<f', struct.pack('<I', 0x37ace4e5))[0])/math.ldexp(1.0,-39):+.3f}u)")

    errs = ((ratios / g6_ora) - 1.0) * (1 << 23)
    v_ora = np.zeros(n_bins, dtype=np.float64)
    m_bin = np.array([1.0 + (b + 0.5) / n_bins for b in range(n_bins)], dtype=np.float64)
    for b in range(n_bins):
        eb = errs[b * per_bin : (b + 1) * per_bin]
        v_ora[b] = 12.0 * float(np.var(eb))

    print(f"Overall mean(12*Var) = {np.mean(v_ora):.4f} -> K_est = {2.0*np.mean(v_ora):.3f} non-pow2 multiplies!")

    # Print high-res sawtooth + finite diff dv[b] = v[b] - v[b-1] to spotlight EVERY upward cliff!
    print("\n  bin |    m_c  | 12*V_ora |   dV    | bar")
    for b in range(n_bins):
        dv = v_ora[b] - v_ora[(b - 1) % n_bins]
        mark = " <--- CLIFF!" if dv > 0.55 else ""
        print(f"  {b:3d} | {m_bin[b]:.5f} | {v_ora[b]:8.3f} | {dv:+7.3f} | {'#' * int(round(v_ora[b]*10))}{mark}")

    # Now fit K=3, 4, 5 sawtooth cliffs directly (fixing final cliff = cross_m(g6_ora) = 1.9742)!
    c_out = cross_m(g6_ora)
    # 1. Check K=2 (1 free cliff)
    grid = np.linspace(1.005, 1.995, 199)
    best2 = min((float(np.mean((sawtooth_theory(m_bin, [c1, c_out]) - v_ora)**2)), c1) for c1 in grid)
    print(f"\n=== Theoretical Sawtooth Fits (fixed final cliff = {c_out:.5f}) ===")
    print(f"  K=2: MSE={best2[0]:.4f}, cliffs=[{best2[1]:.4f}, {c_out:.4f}]")

    # 2. Check K=3 (2 free cliffs)
    g2 = np.linspace(1.01, 1.99, 99)
    S = np.array([sawtooth_theory(m_bin, [c]) for c in g2])  # (99, 64)
    s_out = sawtooth_theory(m_bin, [c_out])
    target3 = v_ora - s_out
    best3 = (1e9, None)
    for i in range(len(g2)):
        rem = target3 - S[i]
        mses = np.mean((S[i:] - rem[None, :])**2, axis=1)
        j = int(np.argmin(mses))
        if mses[j] < best3[0]:
            best3 = (float(mses[j]), (float(g2[i]), float(g2[i+j])))
    print(f"  K=3: MSE={best3[0]:.4f}, cliffs=[{best3[1][0]:.4f}, {best3[1][1]:.4f}, {c_out:.4f}]")

    # 3. Check K=4 (3 free cliffs) — exact coarse grid (50 pts -> 20,000 triples, <0.2 sec!)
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
    print(f"  K=4: MSE={best4[0]:.4f}, cliffs=[{best4[1][0]:.4f}, {best4[1][1]:.4f}, {best4[1][2]:.4f}, {c_out:.4f}]")

    # Refine K=4 around best4 with +-0.04 fine grid!
    cA, cB, cC = best4[1]
    best4f = (1e9, None)
    for a_ in np.linspace(max(1.001, cA-0.05), min(1.999, cA+0.05), 21):
        sa = sawtooth_theory(m_bin, [a_])
        for b_ in np.linspace(max(1.001, cB-0.05), min(1.999, cB+0.05), 21):
            sb = sawtooth_theory(m_bin, [b_])
            cs_grid = np.linspace(max(1.001, cC-0.05), min(1.999, cC+0.05), 21)
            sc = np.array([sawtooth_theory(m_bin, [c_]) for c_ in cs_grid])
            mses = np.mean((sc - (target3 - sa - sb)[None, :])**2, axis=1)
            k = int(np.argmin(mses))
            if mses[k] < best4f[0]:
                best4f = (float(mses[k]), (float(a_), float(b_), float(cs_grid[k])))
    cA, cB, cC = best4f[1]
    pred4 = sawtooth_theory(m_bin, [cA, cB, cC, c_out])
    print(f"  K=4 (refined): MSE={best4f[0]:.4f}, corr={np.corrcoef(v_ora, pred4)[0,1]:+.4f}, cliffs=[{cA:.4f}, {cB:.4f}, {cC:.4f}, {c_out:.4f}]")
    print(f"      -> Partial product mantissas P_j = 2/cliff: [{2/cA:.5f}, {2/cB:.5f}, {2/cC:.5f}, {2/c_out:.5f}]")

    # 4. Also check K=5 (4 free cliffs, e.g. 6.0f + 4 sections -> fix one cliff = 1.333333 = 6.0f!)
    s6 = sawtooth_theory(m_bin, [4.0/3.0])
    target5 = target3 - s6
    best5 = (1e9, None)
    for i in range(len(g3)):
        for j in range(i, len(g3)):
            rem = target5 - S3[i] - S3[j]
            mses = np.mean((S3[j:] - rem[None, :])**2, axis=1)
            k = int(np.argmin(mses))
            if mses[k] < best5[0]:
                best5 = (float(mses[k]), (float(g3[i]), float(g3[j]), float(g3[j+k])))
    print(f"  K=5 (w/ pre6=1.3333): MSE={best5[0]:.4f}, cliffs=[1.3333, {best5[1][0]:.4f}, {best5[1][1]:.4f}, {best5[1][2]:.4f}, {c_out:.4f}]")

    # 5. Also save all_yl0 and all_o0 to disk for instant offline analysis!
    np.savez(SCRATCH / "polish113_data.npz", yl0=np.array(all_yl0, dtype=np.float32), o0=np.array(all_o0, dtype=np.float32), v_ora=v_ora, m_bin=m_bin)
    print(f"Saved {SCRATCH / 'polish113_data.npz'}")


if __name__ == "__main__":
    main()
