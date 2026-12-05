import array
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex


def f2u(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def u2f(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def chain_eval(y, cs):
    v = f32(y)
    for c in cs:
        v = f32(v * c)
    return v


def main():
    sr = 48000.0
    lp4 = design_butt_lp_f32(60.0, 2, sr) * 2
    b0_lp = lp4[0][0]
    b0_lp2 = float(b0_lp) * float(b0_lp)

    # Choose 32 bins of mantissa(yl0) in [1.0, 2.0), with 16 random samples per bin (512 oracle calls -> ~6 sec)!
    n_bins = 32
    per_bin = 16
    rng = np.random.default_rng(1337)

    # Target yl0 in [1.0, 2.0) * 2^-26 (since a in [~0.5, ~1.5] gives yl0 ~ a * (1.53e-5)^2 ~ 2.3e-10)
    # Wait: just pick yl0_tgt in [1.0, 2.0) * 2^-30 and set a = f32(yl0_tgt / b0_lp2)!
    # Check exact exponent of b0_lp2:
    e_base = math.floor(math.log2(b0_lp2))  # a ~ 1..2 gives yl0 ~ 2^e_base .. 2^(e_base+1)
    y_lo = math.ldexp(1.0, e_base)  # mantissa = 1.0

    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    g4 = g_tot ** 0.25

    # Reference chains to compare sawtooth profiles!
    chains = {
        "fold6 (1-mul)":      [f32(6.0 * g_tot)],
        "pre6+onS0 (2-mul)":  [6.0, f32(g_tot)],
        "pre6+uDC (5-mul)":   [6.0, f32(sd[2][0]), f32(sd[3][0]), f32(sd[1][0]), f32(sd[0][0])],
        "uDC+f6s0 (4-mul)":   [f32(sd[2][0]), f32(sd[3][0]), f32(sd[1][0]), f32(6.0 * sd[0][0])],
        "pre6+eqg (5-mul)":   [6.0, f32(g4), f32(g4), f32(g4), f32(g4)],
    }

    print(f"Running Sawtooth Tomography: {n_bins} bins x {per_bin} samples = {n_bins*per_bin} oracle calls...")
    ora_vars = []
    ora_means = []
    mod_vars = {nm: [] for nm in chains}
    bin_centers = []

    g6_ora = 6.0 * 2.06105855e-5  # exact Oracle 6*h_AI[0]
    g6_f64 = 6.0 * g_tot

    for b in range(n_bins):
        m0 = 1.0 + b / n_bins
        m1 = 1.0 + (b + 1) / n_bins
        bin_centers.append(0.5 * (m0 + m1))
        ms = rng.uniform(m0, m1, per_bin)
        errs_ora = []
        errs_mod = {nm: [] for nm in chains}
        for m in ms:
            y_tgt = m * y_lo
            a = f32(y_tgt / b0_lp2)
            yl0 = f32(f32(a * b0_lp) * b0_lp)
            inter = array.array("f", [0.0] * 16); inter[0] = a; inter[1] = a
            o0 = oracle.run_box("VirtBass", inter, block_size=1, overrides=[
                ("VirtBass", 1, 2.0), ("VirtBass", 2, 60.0), ("VirtBass", 3, 4.0)
            ])[0]
            # Relative error in units of 2^-23:
            errs_ora.append(((o0 / (g6_ora * yl0)) - 1.0) * (1 << 23))
            for nm, cs in chains.items():
                mv = chain_eval(yl0, cs)
                errs_mod[nm].append(((mv / (g6_f64 * yl0)) - 1.0) * (1 << 23))
        ora_vars.append(float(np.var(errs_ora)))
        ora_means.append(float(np.mean(errs_ora)))
        for nm in chains:
            mod_vars[nm].append(float(np.var(errs_mod[nm])))

    # Normalize variance by (1/12) so 1 ideal multiply at m=1 has V=1.0, at m=2 has V=0.25 (mean = 0.50)!
    # Wait: integral_1^2 (1/m^2) dm = [-1/m]_1^2 = 0.5! So average of 12*Var across m in [1,2) = 0.5 * K_non_pow2_muls!!
    scale = 12.0
    v_ora = np.array(ora_vars) * scale
    print(f"\n=== ESTIMATED NUMBER OF NON-POW2 MULTIPLIES K = 2 * mean(12 * Var_rel) ===")
    print(f"  ORACLE               : mean(12*Var) = {np.mean(v_ora):.3f}  -> K_est = {2.0*np.mean(v_ora):.2f} multiplies!")
    for nm in chains:
        vm = np.array(mod_vars[nm]) * scale
        corr = float(np.corrcoef(v_ora, vm)[0, 1])
        print(f"  {nm:20s} : mean(12*Var) = {np.mean(vm):.3f}  -> K_est = {2.0*np.mean(vm):.2f} | corr(V_ora, V_mod) = {corr:+.4f}")

    # Print exact sawtooth profile bin by bin!
    # Also mark where y * 6*g_tot crosses a power of 2!
    # Output crossing: m_out = 2^ceil(log2(6*g_tot)) / (6*g_tot) in [1, 2)!
    def cross_m(P):
        # y * P crosses 2^k when m * P_mant == 2 -> m = 2 / P_mant in [1, 2)
        pm = P / math.ldexp(1.0, math.floor(math.log2(P)))
        return 2.0 / pm

    print(f"\n  Known output cliff (6*g_tot): m = {cross_m(g6_ora):.4f}")
    print(f"  Known pre6 cliff   (6.0):     m = {cross_m(6.0):.4f}")
    print("\n  bin |   m_yl0   | 12*V_ora | mean_ora | V_fold6 | V_pre6S0 | V_pre6uDC | V_uDCf6 | bar(V_ora)")
    for b in range(n_bins):
        mc = bin_centers[b]
        vo = v_ora[b]
        bar = "#" * int(round(vo * 8))
        print(f"  {b:3d} | [{1+b/n_bins:.3f},{1+(b+1)/n_bins:.3f}) | {vo:8.3f} | {ora_means[b]:+8.3f} | {mod_vars['fold6 (1-mul)'][b]*12:7.3f} | {mod_vars['pre6+onS0 (2-mul)'][b]*12:8.3f} | {mod_vars['pre6+uDC (5-mul)'][b]*12:9.3f} | {mod_vars['uDC+f6s0 (4-mul)'][b]*12:7.3f} | {bar}")


if __name__ == "__main__":
    main()
