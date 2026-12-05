import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff

lib_v = ctypes.CDLL(str(SCRATCH / "libvdsp_bq1_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib_v.run_vdsp_biquadm1.argtypes = [_f64p, ctypes.c_int, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def snr_db(a, b):
    e = np.sum((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if e == 0 else 10.0 * math.log10(np.sum(b.astype(np.float64) ** 2) / e)


def run_vdsp(sos, x_arr, bs):
    n = len(x_arr)
    flat = array.array("d", [float(f32(v)) for s in sos for v in s])
    out = array.array("f", [0.0] * n)
    lib_v.run_vdsp_biquadm1(
        (ctypes.c_double * len(flat)).from_buffer(flat), len(sos),
        (ctypes.c_float * n).from_buffer(x_arr),
        (ctypes.c_float * n).from_buffer(out), n, bs
    )
    return np.array(out, dtype=np.float32)


def run_m2_ora(x_mono, fc=230.0, p3=4.0, bs=1):
    n = len(x_mono)
    inter = array.array("f", [0.0] * (2 * n))
    for i in range(n): inter[2*i] = x_mono[i]; inter[2*i+1] = x_mono[i]
    out = oracle.run_box("VirtBass", inter, block_size=bs, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3))
    ])
    return np.array(oracle.deinterleave(out, 2)[0], dtype=np.float32)


def antoni_variant(q_terms=8, k_terms=8, q1_terms=4, wa_mode="tan_d", rp_mode="db", u1_mode="naive", k_from_q=True):
    N = 7
    Rp, Rs, fp, fs = 1.0, 100.0, 2000.0, 48000.0
    ep = math.sqrt(10.0 ** (Rp / 10.0) - 1.0)
    es = math.sqrt(10.0 ** (Rs / 10.0) - 1.0)
    if u1_mode == "naive":
        k1 = ep / es
        k1p = math.sqrt(1.0 - k1 * k1)
        sk1p = math.sqrt(k1p)
        u1 = (1.0 - sk1p) / (2.0 * (1.0 + sk1p))
    elif u1_mode == "naive_D":
        # Antoniou Eq 11.35: D = (10^(Rs/10)-1)/(10^(Rp/10)-1), k1 = 1/sqrt(D)
        D_r = (10.0 ** (Rs / 10.0) - 1.0) / (10.0 ** (Rp / 10.0) - 1.0)
        k1p = math.sqrt(1.0 - 1.0 / D_r)
        sk1p = math.sqrt(k1p)
        u1 = (1.0 - sk1p) / (2.0 * (1.0 + sk1p))
    elif u1_mode == "pow025":
        k1 = ep / es
        sk1p = (1.0 - k1 * k1) ** 0.25
        u1 = 0.5 * (1.0 - sk1p) / (1.0 + sk1p)
    elif u1_mode == "pow025_D":
        D_r = (10.0 ** (Rs / 10.0) - 1.0) / (10.0 ** (Rp / 10.0) - 1.0)
        sk1p = (1.0 - 1.0 / D_r) ** 0.25
        u1 = 0.5 * (1.0 - sk1p) / (1.0 + sk1p)
    elif u1_mode == "pow025_es1e5":
        # 10^(100/10) - 1 = 1e10 - 1 vs 1e10!
        k1 = ep / 1e5
        sk1p = (1.0 - k1 * k1) ** 0.25
        u1 = 0.5 * (1.0 - sk1p) / (1.0 + sk1p)

    if q1_terms == 1:
        q1 = u1
    elif q1_terms == 2:
        q1 = u1 + 2.0 * u1**5
    elif q1_terms == 3:
        q1 = u1 + 2.0 * u1**5 + 15.0 * u1**9
    else:
        q1 = u1 + 2.0 * u1**5 + 15.0 * u1**9 + 150.0 * u1**13
    q = q1 ** (1.0 / N)

    num_k = sum(q ** (m * (m + 1)) for m in range(k_terms))
    den_k = 1.0 + 2.0 * sum(q ** (m * m) for m in range(1, k_terms + 1))
    k = 4.0 * math.sqrt(q) * ((num_k / den_k) ** 2)
    sk = math.sqrt(k)

    D = 10.0 ** (Rp / 20.0)
    lam = math.log((D + 1.0) / (D - 1.0)) / (2.0 * N)
    s_num = sum(((-1) ** m) * (q ** (m * (m + 1))) * math.sinh((2 * m + 1) * lam) for m in range(q_terms))
    s_den = 1.0 + 2.0 * sum(((-1) ** m) * (q ** (m * m)) * math.cosh(2 * m * lam) for m in range(1, q_terms + 1))
    sigma0 = abs(2.0 * (q ** 0.25) * s_num / s_den)
    W = math.sqrt((1.0 + k * sigma0 * sigma0) * (1.0 + sigma0 * sigma0 / k))

    if wa_mode == "tan_d":
        wa = math.tan(math.pi * fp / fs)
    elif wa_mode == "tan_pi_f32":
        wa = math.tan(float(f32(math.pi)) * fp / fs)
    elif wa_mode == "tan_f32_arg":
        wa = math.tan(float(f32(math.pi * fp / fs)))
    elif wa_mode == "tan_invK":
        K = 1.0 / math.tan(math.pi * fp / fs)
        wa = 1.0 / K
    w2 = wa * wa

    p0 = sigma0 / sk
    wp0 = wa * p0
    d0 = 1.0 + wp0
    b0_0 = wp0 / d0
    a1_0 = (wp0 - 1.0) / d0

    g_tot = b0_0
    quads = []
    for i in range(1, 4):
        ang = float(i) * math.pi / N
        o_num = sum(((-1) ** m) * (q ** (m * (m + 1))) * math.sin((2 * m + 1) * ang) for m in range(q_terms))
        o_den = 1.0 + 2.0 * sum(((-1) ** m) * (q ** (m * m)) * math.cos(2 * m * ang) for m in range(1, q_terms + 1))
        om_i = 2.0 * (q ** 0.25) * o_num / o_den
        V_i = math.sqrt((1.0 - k * om_i * om_i) * (1.0 - om_i * om_i / k))
        denom = 1.0 + (sigma0 * om_i) ** 2
        pr = (-sigma0 * V_i / denom) / sk
        pi_ = (om_i * W / denom) / sk
        wz = (1.0 / om_i) / sk
        c1 = -2.0 * pr
        c0 = pr * pr + pi_ * pi_
        wz2 = wz * wz
        g_dc = c0 / wz2
        wwz2 = w2 * wz2
        wc1 = wa * c1
        wc0 = w2 * c0
        den0 = 1.0 + wc1 + wc0
        b0j = g_dc * (1.0 + wwz2) / den0
        b1j = g_dc * 2.0 * (wwz2 - 1.0) / den0
        a1j = 2.0 * (wc0 - 1.0) / den0
        a2j = (1.0 - wc1 + wc0) / den0
        g_tot *= b0j
        quads.append((a2j, b0j, b1j / b0j, a1j, a2j))
    quads.sort(key=lambda t: t[0], reverse=True)
    ordered = [quads[1], quads[0], quads[2]]
    sos = [(1.0, f32(q_[2]), 1.0, f32(q_[3]), f32(q_[4])) for q_ in ordered]
    sos.append((f32(g_tot), f32(g_tot), 0.0, f32(a1_0), 0.0))
    return sos, g_tot


def main():
    rng = np.random.default_rng(123)
    wn = array.array("f", [f32(float(v)) for v in rng.standard_normal(4096) * 0.25])
    o1 = run_m2_ora(wn, 230.0, 4.0, 1)
    o8 = run_m2_ora(wn, 230.0, 4.0, 8)
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    ups = {}
    for bs in (1, 8):
        yl = run_vdsp(lp4, wn, bs)
        up = array.array("f", [0.0] * len(wn))
        for i in range(0, len(wn), 6): up[i] = f32(6.0 * float(yl[i]))
        ups[bs] = up

    ref_sos, _ = antoni_variant()
    print("=== Sweep Antoniou theta/nome/wa variants ===")
    configs = [
        ("ref (q8, k8, naive)", dict()),
        ("q_terms=1, k_terms=1", dict(q_terms=1, k_terms=1)),
        ("q_terms=2, k_terms=2", dict(q_terms=2, k_terms=2)),
        ("q_terms=3, k_terms=3", dict(q_terms=3, k_terms=3)),
        ("q_terms=4, k_terms=4", dict(q_terms=4, k_terms=4)),
        ("q_terms=2, k_terms=8", dict(q_terms=2, k_terms=8)),
        ("q_terms=8, k_terms=2", dict(q_terms=8, k_terms=2)),
        ("u1=naive_D",           dict(u1_mode="naive_D")),
        ("u1=pow025",            dict(u1_mode="pow025")),
        ("u1=pow025_D",          dict(u1_mode="pow025_D")),
        ("u1=pow025_es1e5",      dict(u1_mode="pow025_es1e5")),
        ("wa=tan_pi_f32",        dict(wa_mode="tan_pi_f32")),
        ("wa=tan_f32_arg",       dict(wa_mode="tan_f32_arg")),
        ("wa=tan_invK",          dict(wa_mode="tan_invK")),
    ]
    for nm, kw in configs:
        sos, g = antoni_variant(**kw)
        s1 = snr_db(run_vdsp(sos, ups[1], 1), o1)
        s8 = snr_db(run_vdsp(sos, ups[8], 8), o8)
        # Check h[0] and h[1]/h[0]!
        sd_np = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in sos], dtype=np.float64)
        imp = np.zeros(6); imp[0] = 1.0
        h = sosfilt(sd_np, imp)
        diffs = sum(1 for a, b in zip(sos, ref_sos) for x, y in zip(a, b) if x != y)
        print(f"  {nm:22s}: g={f32hex(g)} h1/h0={h[1]/h[0]:.9f} diffs_vs_ref={diffs:2d} | bs1={s1:7.2f} bs8={s8:7.2f}")
    print("  ORACLE TARGET         : g=0x37ace4e5 h1/h0=3.115326582")


if __name__ == "__main__":
    main()
