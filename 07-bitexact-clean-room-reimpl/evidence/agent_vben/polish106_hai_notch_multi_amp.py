import array
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32, design_elliptic_ai_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex
from polish93_hai_fullband_tf import run_vdsp


def main():
    sr = 48000.0
    N = 16384
    L = 12288
    lp4 = design_butt_lp_f32(230.0, 2, sr) * 2
    t = np.arange(N, dtype=np.float64) / sr

    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)

    # Also build f64 exact Antoniou AND f64 exact scipy!
    from scipy import signal
    sos_sp = signal.ellip(7, 1.0, 100.0, 2000.0 / 24000.0, output="sos")
    sos_f64_ant = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in sd], dtype=np.float64)

    models = [
        ("f64 Antoniou",        None, sos_f64_ant),
        ("f64 scipy ellip",     None, sos_sp),
        ("on_s0 (2,3,1,0)",     design_elliptic_ai_f32(), None),
        ("unity_DC (2,3,1,0)",  [tuple(f32(v) for v in sd[i]) for i in (2, 3, 1, 0)], None),
        ("unity_DC (3,2,1,0)",  [tuple(f32(v) for v in sd[i]) for i in (3, 2, 1, 0)], None),
        ("eq_g (2,3,1,0)",      [(f32(g_tot**0.25), f32(g_tot**0.25*sd[i][1]/sd[i][0]), 0.0 if i==0 else f32(g_tot**0.25), f32(sd[i][3]), f32(sd[i][4])) for i in (2, 3, 1, 0)], None),
    ]

    # Average complex tone over 8 different random amplitudes to eliminate float32 rounding noise!
    rng = np.random.default_rng(77)
    amps = [float(f32(v)) for v in rng.uniform(5000.0, 15000.0, 8)]

    probes = [
        ("s3 notch (3792.97 Hz)", 3792.96875, 3792.96875),
        ("s3+notch (3789.06 Hz)", 3789.06250, 3789.06250),
        ("s2 notch (4558.59 Hz)", 3441.40625, 4558.59375),
        ("s2+notch (4562.50 Hz)", 3437.50000, 4562.50000),
    ]
    for pname, f_drv, f_bin in probes:
        k_n = int(round(f_bin / (sr / L)))
        e_vec = np.exp(-2j * np.pi * k_n * np.arange(L) / L) / L
        # Average normalized complex tone c / amp across 8 amplitudes!
        ora_vals = []
        mod_vals = {nm: [] for nm, _, _ in models}
        for amp in amps:
            x = array.array("f", [f32(amp * math.sin(2.0 * math.pi * f_drv * ti)) for ti in t])
            inter = array.array("f", [0.0] * (2 * N))
            for i in range(N): inter[2*i] = x[i]; inter[2*i+1] = x[i]
            ora = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[
                ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
            ]), 2)[0], dtype=np.float64)
            yl = run_vdsp(lp4, x, 1)
            up = array.array("f", [0.0] * N)
            for i in range(0, N, 6): up[i] = f32(6.0 * yl[i])
            ora_vals.append(complex(np.dot(ora[4096:], e_vec)) / amp)
            for nm, sos, sos64 in models:
                if sos64 is not None:
                    y = sosfilt(sos64, np.array(up, dtype=np.float64))
                else:
                    y = np.array(run_vdsp(sos, up, 1), dtype=np.float64)
                mod_vals[nm].append(complex(np.dot(y[4096:], e_vec)) / amp)
        c_ora = np.mean(ora_vals)
        print(f"\n=== 8-amp avg: {pname} | |ORACLE/amp| = {abs(c_ora):.6e} ===")
        for nm, _, _ in models:
            cm = np.mean(mod_vals[nm])
            rel_err = abs(cm - c_ora) / abs(c_ora) * 1e6
            print(f"  {nm:20s}: rel_err = {rel_err:8.2f} ppm | (cm/co - 1) = ({((cm/c_ora).real-1)*1e6:+8.2f}, {(cm/c_ora).imag*1e6:+8.2f}) ppm")


if __name__ == "__main__":
    main()
