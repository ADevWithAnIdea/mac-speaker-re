import array
import ctypes
import itertools
import math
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
from polish22_antoniou_ellip import design_antoniou_ellip
from polish93_hai_fullband_tf import run_vdsp, snr_db


def band_rms(sig, sr=48000.0):
    E = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(len(sig), 1.0 / sr)
    bands = [(0, 100), (100, 300), (300, 600), (600, 1500), (1500, 2500), (2500, 6000)]
    return np.array([float(np.sqrt(np.mean(E[(freqs >= f0) & (freqs < f1)] ** 2))) for f0, f1 in bands])


def main():
    sr, N = 48000.0, 24000
    rng = np.random.default_rng(999)
    x = array.array("f", [f32(float(v)) for v in rng.standard_normal(N) * 0.5])
    inter = array.array("f", [0.0] * (2 * N))
    for i in range(N): inter[2*i] = x[i]; inter[2*i+1] = x[i]

    # Pure Monitor=2 at fc=230, p3=4, bs=1 and bs=8!
    ora1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0),
    ]), 2)[0], dtype=np.float64)
    ora8 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=8, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0),
    ]), 2)[0], dtype=np.float64)

    lp4 = design_butt_lp_f32(230.0, 2, sr) * 2
    yl1 = run_vdsp(lp4, x, 1)
    up1 = array.array("f", [0.0] * N)
    for i in range(0, N, 6): up1[i] = f32(6.0 * yl1[i])

    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    unit_b = [(1.0, f32(s[1]/s[0]), 0.0 if i == 0 else 1.0, f32(s[3]), f32(s[4])) for i, s in enumerate(sd)]

    sos_d = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in sd], dtype=np.float64)
    # Use f32-quantized coeffs in sos_d!
    sos_df32 = np.array([
        [f32(g_tot), f32(g_tot), 0.0, 1.0, f32(sd[0][3]), 0.0],
        [1.0, f32(sd[1][1]/sd[1][0]), 1.0, 1.0, f32(sd[1][3]), f32(sd[1][4])],
        [1.0, f32(sd[2][1]/sd[2][0]), 1.0, 1.0, f32(sd[2][3]), f32(sd[2][4])],
        [1.0, f32(sd[3][1]/sd[3][0]), 1.0, 1.0, f32(sd[3][3]), f32(sd[3][4])],
    ], dtype=np.float64)
    y64 = sosfilt(sos_df32, np.array(up1, dtype=np.float64))

    dna_ora = band_rms(ora1 - y64)
    print(f"Oracle bs=1 vs y64: SNR={snr_db(ora1, y64):.2f} dB | DNA = " + " ".join(f"{v:.2e}" for v in dna_ora))

    # Compare DNA across ALL 24 perms x {on_pos0, on_pos3, on_s0, unity_DC, eq_g}!
    rows = []
    eq = g_tot ** 0.25
    for perm in itertools.permutations([0, 1, 2, 3]):
        for gm in ["on_pos0", "on_pos3", "on_s0", "unity_DC", "eq_g"]:
            sos = []
            for pos, idx in enumerate(perm):
                u = unit_b[idx]
                if gm == "unity_DC": g = sd[idx][0]
                elif gm == "eq_g": g = eq
                elif gm == "on_pos0": g = g_tot if pos == 0 else 1.0
                elif gm == "on_pos3": g = g_tot if pos == 3 else 1.0
                elif gm == "on_s0": g = g_tot if idx == 0 else 1.0
                sos.append((f32(g * u[0]), f32(g * u[1]), f32(g * u[2]), u[3], u[4]))
            m1 = np.array(run_vdsp(sos, up1, 1), dtype=np.float64)
            dna = band_rms(m1 - y64)
            # Log-ratio distance to dna_ora!
            dist = float(np.sqrt(np.mean((np.log(dna / dna_ora)) ** 2)))
            rows.append((dist, snr_db(m1, y64), snr_db(m1, ora1), perm, gm, dna))

    rows.sort()
    print("\n=== Top 15 closest 6-band noise DNA matches to Oracle (bs=1, Monitor=2) ===")
    for dist, sy, so, perm, gm, dna in rows[:15]:
        print(f"  dist={dist:.4f} | vs_y64={sy:6.2f} vs_ora={so:6.2f} | perm={perm} {gm:8s} | " + " ".join(f"{v:.2e}" for v in dna))


if __name__ == "__main__":
    main()
