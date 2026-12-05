"""Step 21: (1) Verify RMS + 1e-6 detector & exact cubic gain chain on Saturator;
(2) Probe Oversampling (os=1) and DeEsser (de=12) structure."""
import array
import math
import random
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

print("=== 1. VERIFY rms_bp / (rms_full + 1e-6) ON system_sounds LF sat_only_os0 ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
N_ss = 65536
lf_sub = oracle.interleave([chs_in[0][:N_ss], chs_in[1][:N_ss]])
ov_lf = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
ref_lf = oracle.run_box("ControlFreakLF", lf_sub, in_ch=2, block_size=512, overrides=ov_lf)

def butter_biquad_sections(order, fc, fs, btype):
    K = math.tan(math.pi * fc / fs); K2 = K*K; secs = []
    for k in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*k + 1) / (2*order))
        norm = 1.0 / (1.0 + c*K + K2)
        b0 = (K2 if btype == "lp" else 1.0) * norm
        b1 = (2.0 if btype == "lp" else -2.0) * b0
        secs.append((b0, b1, b0, 2.0*(K2 - 1.0)*norm, (1.0 - c*K + K2)*norm))
    return secs

def run_biquad_f64(secs, x):
    y = list(x)
    for b0, b1, b2, a1, a2 in secs:
        s1 = s2 = 0.0; out = [0.0]*len(y)
        for i, xi in enumerate(y):
            yi = b0*xi + s1; s1 = b1*xi - a1*yi + s2; s2 = b2*xi - a2*yi; out[i] = yi
        y = out
    return y

secs = butter_biquad_sections(4, 7000.0, 48000.0, "hp") + butter_biquad_sections(2, 13000.0, 48000.0, "lp")
L_in = list(chs_in[0][:N_ss]); R_in = list(chs_in[1][:N_ss])
L_bp = run_biquad_f64(secs, L_in); R_bp = run_biquad_f64(secs, R_in)

c1_0 = u2f(0x3f818043)
c3_0 = u2f(0x3e1d1a85)
for mode in ["rms_2ch_add_1e-6", "rms_1ch_add_1e-6", "rms_2ch_add_1e-6_both"]:
    D = 0.0; r_blk = math.exp(-512.0 / 4800.0)
    pred = array.array("f", [0.0] * (N_ss * 2))
    for blk in range(N_ss // 512):
        pos = blk * 512
        e_full = sum(L_in[k]**2 + R_in[k]**2 for k in range(pos, pos+512))
        e_bp = sum(L_bp[k]**2 + R_bp[k]**2 for k in range(pos, pos+512))
        if mode == "rms_2ch_add_1e-6":
            rat = math.sqrt(e_bp / 1024.0) / (math.sqrt(e_full / 1024.0) + 1e-6)
        elif mode == "rms_1ch_add_1e-6":
            rat = math.sqrt(e_bp / 512.0) / (math.sqrt(e_full / 512.0) + 1e-6)
        else:
            rat = (math.sqrt(e_bp / 1024.0) + 1e-12) / (math.sqrt(e_full / 1024.0) + 1e-6)
        d_blk = max(-120.0, 20.0 * math.log10(max(rat, 1e-6)))
        D = r_blk * D + (1.0 - r_blk) * d_blk
        s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
        S = 10.0 ** (s_db / 20.0)
        c3 = c3_0 * S * S
        for k in range(pos, pos+512):
            xl, xr = L_in[k], R_in[k]
            pred[k*2] = f32(c1_0 * xl - c3 * xl**3)
            pred[k*2+1] = f32(c1_0 * xr - c3 * xr**3)
        if mode == "rms_2ch_add_1e-6" and 8 <= blk <= 12:
            bi = max(range(pos, pos+512), key=lambda k: abs(L_in[k]))
            x = L_in[bi]; y = ref_lf[bi*2]
            D_obs = -30.0 + 2.0 * 10.0 * math.log10(((c1_0*x - y)/x**3) / c3_0)
            print(f"    blk {blk:2d}: D_mod={D:+9.5f} D_obs={D_obs:+9.5f} err={D-D_obs:+.6f}")
    print("  " + oracle.fmt_cmp(mode, oracle.compare_f32(ref_lf, pred)))

print("\n=== 2. PROBE OVERSAMPLING (os=1) AT LOUD vs QUIET AMPLITUDES ===")
# Check if os=1 is 2x upsample -> cubic -> 2x downsample, or 4x!
# Feed 16 kHz sine at amp=0.8 (3rd harmonic = 48 kHz -> aliases to 0 Hz if 1x, to 0 Hz if 2x? Wait: at 96kHz, 3*16=48kHz = Nyquist/2!
# Better: feed 10 kHz sine at amp=0.8! 3rd harmonic = 30 kHz:
#   - 1x (48kHz): 30 kHz aliases to 18 kHz!
#   - 2x (96kHz): 30 kHz is below 48 kHz Nyquist -> filtered out by downsampler -> ZERO 18 kHz alias!
# Feed 18 kHz sine at amp=0.8! 3rd harmonic = 54 kHz:
#   - 2x (96kHz): 54 kHz aliases to 96 - 54 = 42 kHz -> filtered out by downsampler!
# Feed 20 kHz sine at amp=0.8! 3rd harmonic = 60 kHz:
#   - 2x (96kHz): 60 kHz aliases to 96 - 60 = 36 kHz -> filtered out!
# Feed 22 kHz sine -> 3*22 = 66 kHz -> at 2x (96kHz) aliases to 30 kHz (filtered), wait at 2x LPF cuts 20kHz anyway!
# Check ALL os modes 0..7 latency & IR length on quiet impulse at pos=100!
imp = array.array("f", [0.0] * (512 * 2))
imp[100 * 2] = 2.0 ** -10
for os_m in range(8):
    ov = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, os_m), ("ControlFreakHF", 19, 0)]
    o = oracle.run_box("ControlFreakHF", imp, in_ch=2, block_size=512, overrides=ov)
    h = [o[i*2] / (2.0**-10) for i in range(512)]
    nz = [i for i, v in enumerate(h) if abs(v) > 1e-12]
    pk = max(nz, key=lambda i: abs(h[i]))
    print(f"  os_mode={os_m}: fnz={nz[0]-100:3d} lnz={nz[-1]-100:3d} len={len(nz):3d} pk_lag={pk-100:3d} pk={h[pk]:.8f} sum={sum(h):.8f}")

print("\n=== 3. PROBE DE-ESSER PLACEMENT & LINEARITY (os=0 vs os=1, de=0 vs de=12, flavor=0 vs flavor=1) ===")
# WHOA!! Remember flavor=0 was IDENTITY (y = x)!!
# If we set flavor=0, sat=1, os=0, de=12: do we STILL see the DeEsser pre+de-emphasis biquads?
# And what if we test flavor=2 (sin) or flavor=1 with de=12, os=0 on a loud 10kHz sine vs 1kHz sine?
for fl in [0, 1]:
    ov = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 12), ("ControlFreakHF", 10, fl)]
    o = oracle.run_box("ControlFreakHF", imp, in_ch=2, block_size=512, overrides=ov)
    h = [o[i*2] / (2.0**-10) for i in range(512)]
    nz = [i for i, v in enumerate(h) if v != 0.0]
    print(f"  flavor={fl} de=12 os=0 quiet imp: nz={len(nz)} h[100]={h[100]:.10f} h[101]={h[101]:+.3e} h[102]={h[102]:+.3e}")
