import array
import ctypes
import itertools
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish83_hai_antoniou_variants2 import run_vdsp, run_m2_ora, snr_db, f32hex


def main():
    N, Rp, Rs, fp, fs = 7, 1.0, 100.0, 2000.0, 48000.0
    ep = math.sqrt(10.0**(Rp/10.0) - 1.0)
    es = math.sqrt(10.0**(Rs/10.0) - 1.0)
    k1 = ep / es; k1p = math.sqrt(1.0 - k1*k1); sk1p = math.sqrt(k1p)
    u1 = (1.0 - sk1p) / (2.0 * (1.0 + sk1p))
    q1 = u1 + 2*u1**5 + 15*u1**9 + 150*u1**13; q = q1**(1.0/N)
    num_k = sum(q**(m*(m+1)) for m in range(8)); den_k = 1.0 + 2*sum(q**(m*m) for m in range(1,9))
    k = 4*math.sqrt(q)*(num_k/den_k)**2; sk = math.sqrt(k)
    D = 10.0**(Rp/20.0); lam = math.log((D+1)/(D-1))/(2*N)
    s_num = sum(((-1)**m)*q**(m*(m+1))*math.sinh((2*m+1)*lam) for m in range(8))
    s_den = 1.0 + 2*sum(((-1)**m)*q**(m*m)*math.cosh(2*m*lam) for m in range(1,9))
    sigma0 = abs(2*q**0.25*s_num/s_den); W = math.sqrt((1+k*sigma0**2)*(1+sigma0**2/k))
    wa = math.tan(math.pi * fp / fs); w2 = wa * wa

    p0 = sigma0 / sk; wp0 = wa * p0; d0 = 1.0 + wp0
    a1_0 = (wp0 - 1.0) / d0
    # Raw 1st order without H0: (wa / d0) * (1 + z^-1)
    # Full H0 = p0 * prod(c0 / wz2)
    quads = []
    H0_dc = wp0 / d0
    for i in range(1, 4):
        ang = i * math.pi / N
        o_num = sum(((-1)**m)*q**(m*(m+1))*math.sin((2*m+1)*ang) for m in range(8))
        o_den = 1.0 + 2*sum(((-1)**m)*q**(m*m)*math.cos(2*m*ang) for m in range(1,9))
        om_i = 2*q**0.25*o_num/o_den; V_i = math.sqrt((1-k*om_i**2)*(1-om_i**2/k))
        denom = 1+(sigma0*om_i)**2
        pr = (-sigma0*V_i/denom)/sk; pi_ = (om_i*W/denom)/sk; wz = (1/om_i)/sk
        c1 = -2*pr; c0 = pr*pr + pi_*pi_; wz2 = wz*wz
        g_dc = c0 / wz2
        wwz2 = w2 * wz2; wc1 = wa * c1; wc0 = w2 * c0; den0 = 1.0 + wc1 + wc0
        b0_raw = (1.0 + wwz2) / den0
        b1_raw = 2.0 * (wwz2 - 1.0) / den0
        b0_udc = g_dc * b0_raw
        b1_udc = g_dc * b1_raw
        a1j = 2.0 * (wc0 - 1.0) / den0
        a2j = (1.0 - wc1 + wc0) / den0
        H0_dc *= g_dc
        quads.append((a2j, b0_raw, b1_raw, b0_udc, b1_udc, a1j, a2j, 1.0 / den0, b1_raw / b0_raw))
    # Sort ascending by a2 -> [s1, s2, s3]
    quads.sort(key=lambda t: t[0])
    # Sections 0..3: s0, s1, s2, s3
    # Build two new gain modes:
    # A) raw_antoniou: s1..s3 have (b0_raw, b1_raw, b0_raw), s0 has (H0_dc, H0_dc, 0)
    # B) inv_den: s1..s3 have (1/den0, b1n/den0, 1/den0), s0 has remaining gain
    raw_secs = [
        (H0_dc, H0_dc, 0.0, a1_0, 0.0),
        *[(q_[1], q_[2], q_[1], q_[5], q_[6]) for q_ in quads],
    ]
    g_tot = (wp0 / d0) * math.prod(q_[3] for q_ in quads)
    invd_g0 = g_tot / math.prod(q_[7] for q_ in quads)
    invd_secs = [
        (invd_g0, invd_g0, 0.0, a1_0, 0.0),
        *[(q_[7], q_[7]*q_[8], q_[7], q_[5], q_[6]) for q_ in quads],
    ]
    # C) Fold 6.0 into raw_secs[0]
    raw_secs_f6 = list(raw_secs); raw_secs_f6[0] = (6.0*H0_dc, 6.0*H0_dc, 0.0, a1_0, 0.0)

    rng = np.random.default_rng(123)
    wn = array.array("f", [f32(float(v)) for v in rng.standard_normal(4096) * 0.25])
    o1 = run_m2_ora(wn, 230.0, 4.0, 1)
    o4 = run_m2_ora(wn, 230.0, 4.0, 4)
    o8 = run_m2_ora(wn, 230.0, 4.0, 8)
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    ups, ups_no6 = {}, {}
    for bs in (1, 4, 8):
        yl = run_vdsp(lp4, wn, bs)
        up = array.array("f", [0.0] * len(wn))
        up0 = array.array("f", [0.0] * len(wn))
        for i in range(0, len(wn), 6):
            up[i] = f32(6.0 * float(yl[i]))
            up0[i] = float(yl[i])
        ups[bs] = up; ups_no6[bs] = up0

    for nm, secs, udict in [("raw_antoniou", raw_secs, ups), ("raw_antoniou_f6", raw_secs_f6, ups_no6), ("inv_den", invd_secs, ups)]:
        best = (-1, None, 0, 0, 0)
        for perm in itertools.permutations([0, 1, 2, 3]):
            sos = [secs[i] for i in perm]
            s1 = snr_db(run_vdsp(sos, udict[1], 1), o1)
            s4 = snr_db(run_vdsp(sos, udict[4], 4), o4)
            s8 = snr_db(run_vdsp(sos, udict[8], 8), o8)
            if s1 + s8 > best[0]:
                best = (s1 + s8, perm, s1, s4, s8)
        print(f"  {nm:16s} best perm={best[1]}: bs1={best[2]:7.2f} bs4={best[3]:7.2f} bs8={best[4]:7.2f}")

    # Also test: what if H_AI is designed with Antoniou's Rp=1.0, Rs=100.0, fp=2000.0,
    # and we test Monitor=2 with p3=8 (stock LR8_LP @ 119.65 Hz) on system_sounds?
    print("\n=== Check Monitor=2 on system_sounds 2s with fold6_s0 vs on_s0 vs unity_DC ===")
    x_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32")[:96000*2]
    ora_m2 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", x_sys, block_size=512, overrides=[("VirtBass", 1, 2.0)]), 2)[0], dtype=np.float32)
    mono = array.array("f", [f32(0.5 * f32(x_sys[2*i] + x_sys[2*i+1])) for i in range(96000)])
    lp8 = design_butt_lp_f32(119.65323638916016, 4, 48000.0) * 2
    yl_s = run_vdsp(lp8, mono, 512)
    up_s = array.array("f", [0.0] * 96000)
    up_s0 = array.array("f", [0.0] * 96000)
    for i in range(0, 96000, 6):
        up_s[i] = f32(6.0 * float(yl_s[i]))
        up_s0[i] = float(yl_s[i])

    # Build candidates
    sos_on0 = [(1.0, q_[8], 1.0, q_[5], q_[6]) for q_ in (quads[1], quads[2], quads[0])] + [(g_tot, g_tot, 0.0, a1_0, 0.0)]
    sos_f6 = [(1.0, q_[8], 1.0, q_[5], q_[6]) for q_ in (quads[1], quads[2], quads[0])] + [(6.0*g_tot, 6.0*g_tot, 0.0, a1_0, 0.0)]
    sos_udc = [(q_[3], q_[4], q_[3], q_[5], q_[6]) for q_ in (quads[1], quads[2], quads[0])] + [(wp0/d0, wp0/d0, 0.0, a1_0, 0.0)]
    sos_raw = [raw_secs[i] for i in (2, 3, 1, 0)]
    for nm, sos, u in [("on_s0 (current)", sos_on0, up_s), ("fold6_s0", sos_f6, up_s0), ("unity_DC", sos_udc, up_s), ("raw_antoniou", sos_raw, up_s)]:
        m = run_vdsp(sos, u, 512)
        print(f"  sys_2s Mon=2 {nm:16s}: SNR={snr_db(m, ora_m2):7.2f} dB, max_abs={np.max(np.abs(m.astype(np.float64)-ora_m2.astype(np.float64))):.3e}")


if __name__ == "__main__":
    main()
