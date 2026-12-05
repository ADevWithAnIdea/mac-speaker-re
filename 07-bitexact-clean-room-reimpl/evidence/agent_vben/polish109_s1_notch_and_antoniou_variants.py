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


def f2u(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def u2f(h): return struct.unpack("<f", struct.pack("<I", h))[0]
def ulp_of(x):
    ax = abs(x)
    return math.ldexp(1.0, math.floor(math.log2(ax)) - 23) if ax > 0 else 0.0


def main():
    sr = 48000.0
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    b1n = [s[1] / s[0] for s in sd]
    sos_f64 = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in sd], dtype=np.float64)

    # 1. Exact s1, s2, s3 notch sniper (using ACTUAL s1 notch 7507.8125 / 7511.71875 Hz!)
    N = 16384; L = 12288
    t = np.arange(N, dtype=np.float64) / sr
    lp4_230 = design_butt_lp_f32(230.0, 2, sr) * 2
    rng = np.random.default_rng(77)
    amps_hi = [float(f32(v)) for v in rng.uniform(5000.0, 15000.0, 8)]
    amps_s1 = [float(f32(v)) for v in rng.uniform(500.0, 1500.0, 8)]

    # Build candidate models (all run through vDSP bs=1!)
    def mk_sos(b0s, perm=(2, 3, 1, 0)):
        out = []
        for i in perm:
            b0 = f32(b0s[i])
            b1 = f32(b0s[i] * b1n[i])
            b2 = 0.0 if i == 0 else b0
            out.append((b0, b1, b2, f32(sd[i][3]), f32(sd[i][4])))
        return out

    g4 = g_tot ** 0.25
    models = [
        ("f64_Antoniou",       None, sos_f64, False),
        ("on_s0 (2,3,1,0)",    mk_sos([g_tot, 1.0, 1.0, 1.0]), None, False),
        ("unity_DC (2,3,1,0)", mk_sos([sd[i][0] for i in range(4)]), None, False),
        ("unity_DC (3,2,1,0)", mk_sos([sd[i][0] for i in range(4)], (3,2,1,0)), None, False),
        ("eq_g (2,3,1,0)",     mk_sos([g4]*4), None, False),
        ("eq_g+f6_s3",         mk_sos([g4, g4, g4, 6.0*g4]), None, True),
        ("unity_DC+f6_s0",     mk_sos([6.0*sd[0][0], sd[1][0], sd[2][0], sd[3][0]]), None, True),
    ]

    probes = [
        ("s1 L (7507.8125 Hz)",  8000.0 - 7507.81250, 7507.81250, amps_s1, 1),
        ("s1 R (7511.71875 Hz)", 8000.0 - 7511.71875, 7511.71875, amps_s1, 1),
        ("s2 L (4558.59375 Hz)", 8000.0 - 4558.59375, 4558.59375, amps_hi, 2),
        ("s2 R (4562.50000 Hz)", 8000.0 - 4562.50000, 4562.50000, amps_hi, 2),
        ("s3 L (3789.0625 Hz)",  3789.06250,          3789.06250, amps_hi, 3),
        ("s3 R (3792.96875 Hz)", 3792.96875,          3792.96875, amps_hi, 3),
    ]

    print("=== 1. Exact Notch Sniper across s1, s2, s3 (Oracle vs vDSP models @ bs=1) ===")
    dz_est = {1: [], 2: [], 3: []}
    for pname, f_drv, f_bin, amps, sec_idx in probes:
        k_n = int(round(f_bin / (sr / L)))
        e_vec = np.exp(-2j * np.pi * k_n * np.arange(L) / L) / L
        du = ulp_of(f32(b1n[sec_idx]))
        sos_p1 = sos_f64.copy(); sos_p1[sec_idx, 1] = sos_p1[sec_idx, 0] * (b1n[sec_idx] + du)

        ora_v = []; p1_v = []
        mod_v = {nm: [] for nm, _, _, _ in models}
        for amp in amps:
            x = array.array("f", [f32(amp * math.sin(2.0 * math.pi * f_drv * ti)) for ti in t])
            inter = array.array("f", [0.0] * (2 * N))
            for i in range(N): inter[2*i] = x[i]; inter[2*i+1] = x[i]
            ora = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[
                ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
            ]), 2)[0], dtype=np.float64)
            yl = run_vdsp(lp4_230, x, 1)
            up6 = array.array("f", [0.0] * N)
            up1 = array.array("f", [0.0] * N)
            for i in range(0, N, 6):
                up6[i] = f32(6.0 * yl[i])
                up1[i] = yl[i]
            ora_v.append(complex(np.dot(ora[4096:], e_vec)) / amp)
            yp1 = sosfilt(sos_p1, np.array(up6, dtype=np.float64))
            p1_v.append(complex(np.dot(yp1[4096:], e_vec)) / amp)
            for nm, sos, sos64, is_f6 in models:
                if sos64 is not None:
                    y = sosfilt(sos64, np.array(up6, dtype=np.float64))
                else:
                    y = np.array(run_vdsp(sos, up1 if is_f6 else up6, 1), dtype=np.float64)
                mod_v[nm].append(complex(np.dot(y[4096:], e_vec)) / amp)

        co = np.mean(ora_v); c0 = np.mean(mod_v["f64_Antoniou"]); c1 = np.mean(p1_v)
        sens = ((c1 / c0).real - 1.0) * 1e6
        diff = ((co / c0).real - 1.0) * 1e6
        f64_m_f32 = (b1n[sec_idx] - f32(b1n[sec_idx])) / du
        dz_rel_f32 = diff / sens + f64_m_f32
        dz_est[sec_idx].append(dz_rel_f32)
        print(f"\n  {pname} (|Ora/amp|={abs(co):.4e}, sens(+1u)={sens:+.1f} ppm -> Ora dz_rel_f32={dz_rel_f32:+.3f}u)")
        for nm, _, _, _ in models:
            cm = np.mean(mod_v[nm])
            re = ((cm / co).real - 1.0) * 1e6
            im = (cm / co).imag * 1e6
            print(f"    {nm:20s}: vs Ora = ({re:+8.2f}, {im:+7.2f}) ppm  (|err|={abs(cm-co)/abs(co)*1e6:7.2f} ppm)")

    print("\n=== SUMMARY OF ORACLE dz_rel_f32 ===")
    for i in [1, 2, 3]:
        print(f"  s{i}: dz_rel_f32 = {np.mean(dz_est[i]):+.3f} ULP (L={dz_est[i][0]:+.3f}, R={dz_est[i][1]:+.3f}) | f64-f32 = {(b1n[i]-f32(b1n[i]))/ulp_of(f32(b1n[i])):+.3f}u")

    # 2. Check Antoniou truncation / f32-formula effects on g_tot and poles!
    print("\n=== 2. Check Antoniou q_terms / q1 truncation / f32-from-a1a2 b0 ===")
    for qt in [1, 2, 3, 4, 5, 6, 8]:
        _, sd_q = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=qt)
        gt_q = math.prod(s[0] for s in sd_q)
        pdiff = sum(1 for i in range(4) for j in [3, 4] if f2u(sd_q[i][j]) != f2u(sd[i][j]))
        print(f"  q_terms={qt}: gt={gt_q:.12e} (vs 0x37ace4e5 = {(gt_q-u2f(0x37ace4e5))/ulp_of(gt_q):+.3f}u) | pole_f32_diffs={pdiff}")

    # Check b0_k = f32((1 + a1 + a2) / (2 + b1n)) from f32 a1, a2!
    b0_from_f32_a = []
    for i in range(4):
        a1f = f32(sd[i][3]); a2f = f32(sd[i][4]); b1nf = f32(b1n[i])
        if i == 0:
            b0f = f32(f32(1.0 + a1f) * 0.5)
        else:
            b0f = f32(f32(f32(1.0 + a1f) + a2f) / f32(2.0 + b1nf))
        b0_from_f32_a.append(b0f)
    prod_a = math.prod(b0_from_f32_a)
    print(f"  b0 from f32(1+a1+a2)/(2+b1n): prod={prod_a:.12e} (vs 0x37ace4e5 = {(prod_a-u2f(0x37ace4e5))/ulp_of(g_tot):+.3f}u) | b0={[f32hex(v) for v in b0_from_f32_a]}")
    b0_from_f32_a2 = [f32(f32(1.0 + f32(sd[0][3])) * 0.5)] + [
        f32(f32(f32(1.0 + f32(sd[i][4])) + f32(sd[i][3])) / f32(2.0 + f32(b1n[i]))) for i in range(1, 4)
    ]
    prod_a2 = math.prod(b0_from_f32_a2)
    print(f"  b0 from f32(1+a2+a1)/(2+b1n): prod={prod_a2:.12e} (vs 0x37ace4e5 = {(prod_a2-u2f(0x37ace4e5))/ulp_of(g_tot):+.3f}u) | b0={[f32hex(v) for v in b0_from_f32_a2]}")

    # 3. Check SNR of eq_g+f6_s3 and unity_DC+f6_s0 on Monitor=2 noise @ bs=1 and bs=512!
    print("\n=== 3. Monitor=2 White Noise SNR @ bs=1 and bs=512 ===")
    rng2 = np.random.default_rng(123)
    xn = array.array("f", [f32(float(v)) for v in rng2.uniform(-0.5, 0.5, 4096)])
    inter = array.array("f", [0.0] * (2 * 4096))
    for i in range(4096): inter[2*i] = xn[i]; inter[2*i+1] = xn[i]
    lp8 = design_butt_lp_f32(119.65323638916016, 4, sr) * 2
    for bs in [1, 512]:
        ora = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=bs, overrides=[("VirtBass", 1, 2.0)]), 2)[0], dtype=np.float64)
        yl = run_vdsp(lp8, xn, bs)
        up6 = array.array("f", [0.0] * 4096); up1 = array.array("f", [0.0] * 4096)
        for i in range(0, 4096, 6): up6[i] = f32(6.0 * yl[i]); up1[i] = yl[i]
        print(f"  --- bs = {bs} ---")
        for nm, sos, sos64, is_f6 in models:
            if sos64 is not None:
                y = sosfilt(sos64, np.array(up6, dtype=np.float64))
            else:
                y = np.array(run_vdsp(sos, up1 if is_f6 else up6, bs), dtype=np.float64)
            err = y - ora
            snr = 10.0 * math.log10(np.sum(ora**2) / max(np.sum(err**2), 1e-30))
            diffs = int(np.sum(np.frombuffer(np.float32(y).tobytes(), np.uint32) != np.frombuffer(np.float32(ora).tobytes(), np.uint32)))
            print(f"    {nm:20s}: SNR = {snr:7.2f} dB  diffs={diffs}/4096  max_abs={np.max(np.abs(err)):.3e}")


if __name__ == "__main__":
    main()
