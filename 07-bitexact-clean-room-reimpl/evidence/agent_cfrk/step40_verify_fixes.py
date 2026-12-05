"""Step 40: Check (1) os=1 startup zeroing & frame 423448, (2) TP=1 max(|x|, |tp|), (3) DeEsser vs detector order."""
import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

print("=== 1. CHECK OS=1 AT f=0..30 ON CONSTANT DC=0.5 & AT FRAME 423448 OF system_sounds ===")
dc = array.array("f", [0.5] * (128 * 2))
ov_os1 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 19, 0)]
o_dc = oracle.run_box("ControlFreakHF", dc, 2, block_size=128, overrides=ov_os1)
print("  DC=0.5 through sat_only os=1 (f=0..32):")
for f in range(32):
    print(f"    f={f:2d}: out={o_dc[f*2]:+.9f}")

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
hf_in = oracle.interleave([chs_in[2], chs_in[3]])
print("\n  Inspect hf_in around frame 423424 (f=423415..423455):")
for f in range(423418, 423452, 2):
    print(f"    f={f:6d}: inL={chs_in[2][f]:+.6f} inR={chs_in[3][f]:+.6f}")
# Check if frame 423448 is a high-frequency transient (like 18-22 kHz!) where g_opt differs from true g_os1!
# Compute 32-point DFT around frame 423424..423456!
import cmath
seg = [chs_in[2][f] for f in range(423410, 423474)]
print("  Spectrum of hf_in[423410..423474] (64-pt DFT, bin k -> k*750 Hz):")
for k in range(0, 33, 2):
    z = sum(seg[n] * cmath.exp(-1j*2*math.pi*k*n/64.0) for n in range(64))
    if abs(z) > 0.01:
        print(f"    bin {k:2d} ({k*750:5d} Hz): mag={abs(z):.5f}")

# Check if oracle os=1 with flavor=0 on FULL hf_in ALSO has 5.2e-5 at 423448!
ov_os1_f0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0)]
ref_f0 = oracle.run_box("ControlFreakHF", hf_in, 2, block_size=512, overrides=ov_os1_f0)
pred_f0 = Stage09ControlFreak.from_introspect("ControlFreakHF", enable_limiter=0, deesser_strength=0.0, sat_flavor=0).process_interleaved(hf_in, 2, block_size=512)
print("  FULL hf_in flavor=0 os=1:", oracle.fmt_cmp("f0_os1", oracle.compare_f32(ref_f0, pred_f0)))
wi = max(range(len(ref_f0)), key=lambda i: abs(ref_f0[i] - pred_f0[i]))
print(f"    worst frame={wi//2}: ref={ref_f0[wi]:+.8f} pred={pred_f0[wi]:+.8f} diff={ref_f0[wi]-pred_f0[wi]:+.3e}")

print("\n=== 2. CHECK DE-ESSER ORDER RELATIVE TO 7k..13k DETECTOR ===")
# Feed 10 kHz sine + DC (or loud 10 kHz sine) with de=0 vs de=12, os=0, flavor=1:
# If 7k..13k detector runs AFTER de_pre, then de=12 cuts 10 kHz by -12 dB, shifting D by -12 dB!!
N = 32000
s = array.array("f", [0.0] * (N * 2))
for i in range(N):
    v = 0.8 * (1.0 + 0.06 * math.cos(2 * math.pi * 10000.0 * i / 48000.0))
    s[i*2] = v; s[i*2+1] = v
for de in [0, 12]:
    ov = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, de), ("ControlFreakHF", 17, 20.0)]
    o = oracle.run_box("ControlFreakHF", s, 2, block_size=64, overrides=ov)
    # Measure DC component at end (where H_pre(0)=H_post(0)=1 -> y_dc = c1*0.8 - c3*0.8^3!)
    y_dc = sum(o[i*2] for i in range(N - 480, N)) / 480.0
    c1 = 1.011726737; c3_max = 0.1534217
    c3 = (c1*0.8 - y_dc) / (0.8**3)
    sdb = 10.0 * math.log10(max(c3 / c3_max, 1e-12))
    print(f"  DC+0.06*cos(10k) de={de:2d}: y_dc={y_dc:.8f} -> S_dB={sdb:+.5f}")
