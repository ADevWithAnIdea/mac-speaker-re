import array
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
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff


def f32_to_hex(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def hex_to_f32(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def main():
    base_a = f32_to_hex(1.0)
    amps = [hex_to_f32(base_a + k) for k in range(129)]
    # Collect oracle m0[0..128]
    m0_ora = []
    for a in amps:
        inter = array.array("f", [0.0] * 32)
        inter[0] = a; inter[1] = a
        out = oracle.run_box("VirtBass", inter, block_size=1, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 60.0), ("VirtBass", 3, 4.0)
        ])
        m0_ora.append(out[0])
    h_ora = [f32_to_hex(v) for v in m0_ora]
    dm_ora = np.array([h_ora[i+1] - h_ora[i] for i in range(128)], dtype=np.int32)

    lp4 = design_butt_lp_f32(60.0, 2, 48000.0) * 2
    b0_lp = lp4[0][0]
    yl0s = [f32(f32(a * b0_lp) * b0_lp) for a in amps]
    up0s = [f32(6.0 * y) for y in yl0s]

    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)

    # Compute L_inf and L_2 norms of unit-b0 sections s0..s3
    w = np.linspace(0, math.pi, 4096)
    linf = []
    l2 = []
    for i, s in enumerate(sd):
        b = [1.0, s[1]/s[0], 0.0 if i == 0 else 1.0]
        a = [1.0, s[3], s[4]]
        _, H = freqz(b, a, worN=w)
        linf.append(float(np.max(np.abs(H))))
        l2.append(float(np.sqrt(np.mean(np.abs(H) ** 2))))

    # Build candidate multiplier sequences applied to yl0 (including 6.0 in exact position!)
    u = [f32(s[0]) for s in sd]
    eq = f32(g_tot ** 0.25)
    # Individual Linf scaling: each section divided by linf[i], remainder on last
    b_linf = [f32(1.0 / linf[i]) for i in range(4)]
    rem_linf = f32(g_tot * math.prod(linf))
    # Cumulative Linf on perm (2, 3, 1, 0):
    def cum_scale(perm, norm="inf"):
        b0s = []
        H_cum = np.ones_like(w, dtype=np.complex128)
        prod_g = 1.0
        for pos, i in enumerate(perm):
            s = sd[i]
            b = [1.0, s[1]/s[0], 0.0 if i == 0 else 1.0]
            a = [1.0, s[3], s[4]]
            _, Hi = freqz(b, a, worN=w)
            H_cum = H_cum * Hi
            if pos < 3:
                sc = float(np.max(np.abs(H_cum))) if norm == "inf" else float(np.sqrt(np.mean(np.abs(H_cum)**2)))
                gi = 1.0 / sc
                H_cum = H_cum * gi
                b0s.append(f32(gi))
                prod_g *= gi
            else:
                b0s.append(f32(g_tot / prod_g))
        return b0s

    cands = [
        ("pre6 + on_s0 (e5)",         [f32(6.0), hex_to_f32(0x37ace4e5)]),
        ("pre6 + on_s0 (e6)",         [f32(6.0), hex_to_f32(0x37ace4e6)]),
        ("post6 + on_s0 (e5)",        [hex_to_f32(0x37ace4e5), f32(6.0)]),
        ("post6 + on_s0 (e6)",        [hex_to_f32(0x37ace4e6), f32(6.0)]),
        ("fold6 (abac)",              [hex_to_f32(0x3901abac)]),
        ("pre6 + unity_DC (2310)",    [f32(6.0), u[2], u[3], u[1], u[0]]),
        ("post6 + unity_DC (2310)",   [u[2], u[3], u[1], u[0], f32(6.0)]),
        ("pre6 + eq_g",               [f32(6.0), eq, eq, eq, eq]),
        ("post6 + eq_g",              [eq, eq, eq, eq, f32(6.0)]),
        ("pre6 + cum_inf (2310)",     [f32(6.0)] + cum_scale((2, 3, 1, 0), "inf")),
        ("post6 + cum_inf (2310)",    cum_scale((2, 3, 1, 0), "inf") + [f32(6.0)]),
        ("pre6 + cum_l2 (2310)",      [f32(6.0)] + cum_scale((2, 3, 1, 0), "l2")),
        ("post6 + cum_l2 (2310)",     cum_scale((2, 3, 1, 0), "l2") + [f32(6.0)]),
        ("pre6 + cum_inf (3210)",     [f32(6.0)] + cum_scale((3, 2, 1, 0), "inf")),
        ("pre6 + cum_inf (0123)",     [f32(6.0)] + cum_scale((0, 1, 2, 3), "inf")),
        ("pre6 + ind_inf (2310)",     [f32(6.0), b_linf[2], b_linf[3], b_linf[1], f32(b_linf[0] * rem_linf)]),
    ]

    print(f"Oracle dm counts: { {int(v): int(np.sum(dm_ora==v)) for v in sorted(set(dm_ora))} }")
    print("\n=== Compare candidate multiplier chains on dm[0..127] and m0[0..128] ===")
    for nm, seq in cands:
        hm = []
        for y in yl0s:
            v = y
            for c in seq:
                v = f32(v * c)
            hm.append(f32_to_hex(v))
        dm = np.array([hm[i+1] - hm[i] for i in range(128)], dtype=np.int32)
        match_dm = int(np.sum(dm == dm_ora))
        corr_dm = float(np.corrcoef(dm, dm_ora)[0, 1]) if np.std(dm) > 0 else 0.0
        zero_m0 = sum(1 for a, b in zip(hm, h_ora) if a == b)
        max_u = max(abs(a - b) for a, b in zip(hm, h_ora))
        cnts = {int(v): int(np.sum(dm==v)) for v in sorted(set(dm))}
        print(f"  {nm:26s} | dm_match={match_dm:3d}/128 corr={corr_dm:+.4f} | m0_exact={zero_m0:3d}/129 max_u={max_u} | cnts={cnts}")

    # ALSO TEST: what if 6.0 is applied BEFORE LR4_LP?! Wait: 6.0 * a -> LR4_LP -> H_AI!
    print("\n=== Test 6.0 applied BEFORE LR4_LP vs BETWEEN LR4_LP sections vs AFTER! ===")
    for nm, fn in [
        ("6*a -> b0 -> b0 -> g(e5)", lambda a: f32(f32(f32(f32(6.0 * a) * b0_lp) * b0_lp) * hex_to_f32(0x37ace4e5))),
        ("6*a -> b0 -> b0 -> g(e6)", lambda a: f32(f32(f32(f32(6.0 * a) * b0_lp) * b0_lp) * hex_to_f32(0x37ace4e6))),
        ("a -> b0 -> b0 -> 6*g -> NO: f64", lambda a: f32(float(a) * float(b0_lp) * float(b0_lp) * 6.0 * float(hex_to_f32(0x37ace4e5)))),
    ]:
        hm = [f32_to_hex(fn(a)) for a in amps]
        dm = np.array([hm[i+1] - hm[i] for i in range(128)], dtype=np.int32)
        corr_dm = float(np.corrcoef(dm, dm_ora)[0, 1]) if np.std(dm) > 0 else 0.0
        print(f"  {nm:32s} | dm_match={int(np.sum(dm==dm_ora)):3d}/128 corr={corr_dm:+.4f} | m0_exact={sum(1 for a,b in zip(hm,h_ora) if a==b):3d}/129")

    # CRITICAL CHECK: Look at yl0s[k+1] - yl0s[k] itself!!
    h_yl = [f32_to_hex(y) for y in yl0s]
    dm_yl = np.array([h_yl[i+1] - h_yl[i] for i in range(128)], dtype=np.int32)
    print(f"\n  yl0 dm counts: { {int(v): int(np.sum(dm_yl==v)) for v in sorted(set(dm_yl))} }")
    # And check 6.0 * yl0 dm!
    h_up = [f32_to_hex(u_) for u_ in up0s]
    dm_up = np.array([h_up[i+1] - h_up[i] for i in range(128)], dtype=np.int32)
    print(f"  6*yl0 dm[0..15]: {dm_up[:16].tolist()}, corr(dm_up, dm_ora) = {np.corrcoef(dm_up, dm_ora)[0,1]:+.4f}")


if __name__ == "__main__":
    main()
