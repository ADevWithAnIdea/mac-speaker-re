import array
import ctypes
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff
from polish29_wet_alc0_alc1 import design_butt_hp_exact1, design_butt_lp_exact1
from polish31_wet_exact import run_m3


def main():
    fc = 119.65323638916016
    f_hi = 374.98126220703125

    targets = [
        ("Butt1_LP @ 48k (fc=119.65)", fc, 48000.0, 0xbf7c057f),
        ("Butt1_HP @ 8k  (fc=119.65)", fc, 8000.0,  0xbf69017d),
        ("Butt1_LP @ 8k  (f_hi=375) ", f_hi, 8000.0, 0xbf3ddd8f),
    ]

    def f32u(x):
        return struct.unpack("<I", struct.pack("<f", f32(x)))[0]

    def formulas(f, sr):
        pi_f = f32(math.pi)
        w0_f = f32(f32(f32(2.0 * pi_f) * f32(f)) / f32(sr))
        w0_f2 = f32(f32(2.0 * pi_f) * f32(f32(f) / f32(sr)))
        sn_f = libm.sinf(ctypes.c_float(w0_f)); cs_f = libm.cosf(ctypes.c_float(w0_f))
        k_f1 = libm.tanf(ctypes.c_float(f32(0.5 * w0_f)))
        k_f2 = libm.tanf(ctypes.c_float(f32(f32(pi_f * f32(f)) / f32(sr))))
        k_f3 = libm.tanf(ctypes.c_float(f32(pi_f * f32(f32(f) / f32(sr)))))
        k_d = math.tan(math.pi * f / sr)
        w0_d = 2.0 * math.pi * f / sr
        return {
            "f32 (tanf(0.5*w0)-1)/(k+1)": f32(f32(k_f1 - 1.0) / f32(k_f1 + 1.0)),
            "f32 (tanf(pi*f/sr)-1)/(k+1)": f32(f32(k_f2 - 1.0) / f32(k_f2 + 1.0)),
            "f32 (tanf(pi*(f/sr))-1)/(k+1)": f32(f32(k_f3 - 1.0) / f32(k_f3 + 1.0)),
            "f32 (sinf(w0)-1)/cosf(w0)": f32(f32(sn_f - 1.0) / cs_f),
            "f32 -(1-sinf(w0))/cosf(w0)": f32(-f32(f32(1.0 - sn_f) / cs_f)),
            "f32 (sinf(w0)-1-cosf)/(sin+1+cos)": f32(f32(sn_f - f32(1.0 + cs_f)) / f32(sn_f + f32(1.0 + cs_f))),
            "f64 (tan(pi*f/sr)-1)/(k+1)": f32((k_d - 1.0) / (k_d + 1.0)),
            "f64 (sin(w0)-1)/cos(w0)": f32((math.sin(w0_d) - 1.0) / math.cos(w0_d)),
            "f32 -cos/(1+sin)": f32(-f32(cs_f / f32(1.0 + sn_f))),
            "f64 -cos/(1+sin)": f32(-math.cos(w0_d) / (1.0 + math.sin(w0_d))),
            "f32 (1-k)/(1+k) negated": f32(-f32(f32(1.0 - k_f1) / f32(1.0 + k_f1))),
            "f32 (tanf(0.5*w0_f2)-1)/(k+1)": f32(f32(libm.tanf(ctypes.c_float(f32(0.5 * w0_f2))) - 1.0) / f32(libm.tanf(ctypes.c_float(f32(0.5 * w0_f2))) + 1.0)),
            "f32 exp(-w0)": f32(-libm.expf(ctypes.c_float(f32(-w0_f)))),
        }

    print("=== 1. Match ALL THREE exact Butt1 a1 targets ===")
    all_names = list(formulas(fc, 48000.0).keys())
    for nm in all_names:
        errs = []
        for tname, f, sr, tgt in targets:
            v = formulas(f, sr)[nm]
            u = f32u(v)
            d = int(u) - int(tgt)
            errs.append(f"{d:+2d} (0x{u:08x})")
        mark = "  <=== 0 ULP ALL 3!!!" if all(e.startswith("+0") or e.startswith(" 0") for e in errs) else ""
        print(f"  {nm:35s}: " + " | ".join(errs) + mark)

    # 2. Check our Stock Monitor=3 (ALC=0 AND ALC=1) with exact a1 = f32(-cos/(1+sin)) / f64 (tan-1)/(tan+1)!!
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    ell = [(f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in [sd[3], sd[2], sd[1]]] + [
        (f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))
    ]
    lp8_48 = butt_lp_exact(fc, 4) * 2
    hp8 = design_butt_hp_exact1(fc, 3, 8000.0, exact_1st=True)
    lp8 = design_butt_lp_exact1(f_hi, 3, 8000.0, exact_1st=True)
    # Fix 1st-order a1 using f64 (tan(pi*f/sr)-1)/(tan+1)!
    k_hp = math.tan(math.pi * fc / 8000.0); a1_hp = f32((k_hp - 1.0) / (k_hp + 1.0)); b0_hp = f32(f32(1.0 - a1_hp) * 0.5)
    k_lp = math.tan(math.pi * f_hi / 8000.0); a1_lp = f32((k_lp - 1.0) / (k_lp + 1.0)); b0_lp = f32(f32(1.0 + a1_lp) * 0.5)
    hp8[1] = (b0_hp, f32(-b0_hp), f32(0.0), a1_hp, f32(0.0))
    lp8[1] = (b0_lp, b0_lp, f32(0.0), a1_lp, f32(0.0))

    print("\n=== 2. Stock Monitor=3 (ALC=0) with exact Butt1 + vvtanhf (bs=512) ===")
    for cap in ("system_sounds_v100_Poff", "speech_v100_Poff", "music_synth_v100_Poff", "bass_sines_v100_Poff"):
        x = oracle.read_f32(oracle.CAPTURES_DIR / cap / "01_Norm.f32")[:96000 * 2]
        oo = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)]), 2)[0]
        pred = run_m3(x, 512, lp8_48, hp8 + hp8 + lp8, lp8, ell, -1, 1, 1, nld_mode=1, alc_on=0)
        st = oracle.compare_f32(oo, pred)
        print(f"  {cap:26s}: snr={st['snr_db']:6.2f} dB, max_abs={st['max_abs']:.3e}")

    print("\n=== 3. Stock Monitor=3 (ALC=1) with exact Butt1 + vvtanhf + f32_expf (bs=512) ===")
    ba_f = libm.expf(ctypes.c_float(-2.5)); aa_f = f32(1.0 - ba_f)
    br_f = libm.expf(ctypes.c_float(f32(-1.0 / 4000.0))); ar_f = f32(1.0 - br_f)
    ba_d = f32(math.exp(-2.5)); aa_d = f32(1.0 - math.exp(-2.5))
    br_d = f32(math.exp(-1.0 / 4000.0)); ar_d = f32(1.0 - math.exp(-1.0 / 4000.0))
    caps = {}
    for cap in ("system_sounds_v100_Poff", "speech_v100_Poff", "music_synth_v100_Poff", "bass_sines_v100_Poff"):
        x = oracle.read_f32(oracle.CAPTURES_DIR / cap / "01_Norm.f32")[:96000 * 2]
        oo = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)]), 2)[0]
        caps[cap[:5]] = (x, oo)

    for nm, aa, ba, ar, br, am, dm in [
        ("f32_expf s+a(x-s)  div0", aa_f, ba_f, ar_f, br_f, 0, 0),
        ("f32_expf s+a(x-s)  div2", aa_f, ba_f, ar_f, br_f, 0, 2),
        ("f32_expf fma(a,dx) div0", aa_f, ba_f, ar_f, br_f, 1, 0),
        ("f32_expf fma(a,dx) div2", aa_f, ba_f, ar_f, br_f, 1, 2),
        ("f32_expf b*s+a*x   div0", aa_f, ba_f, ar_f, br_f, 2, 0),
        ("f32_expf fma(b,s)  div0", aa_f, ba_f, ar_f, br_f, 3, 0),
        ("f32_expf fma(b,s)  div2", aa_f, ba_f, ar_f, br_f, 3, 2),
        ("f64->f32 s+a(x-s)  div2", aa_d, ba_d, ar_d, br_d, 0, 2),
    ]:
        res = []
        for cn, (x, oo) in caps.items():
            pred = run_m3(x, 512, lp8_48, hp8 + hp8 + lp8, lp8, ell, -1, 1, 1,
                          nld_mode=1, alc_on=1, alc_mode=am, div_mode=dm,
                          a_att=aa, b_att=ba, a_rel=ar, b_rel=br, H=4001)
            res.append(f"{cn}:{oracle.compare_f32(oo, pred)['snr_db']:6.2f}")
        print(f"  {nm:26s} | " + " | ".join(res))


if __name__ == "__main__":
    main()
