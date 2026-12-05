"""Step 39: Diagnose (1) os=1 boundary burst at 423448 & loud multi-tone, (2) TP=1 on loud multi-tone,
(3) DeEsser on loud multi-tone."""
import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
hf_in = oracle.interleave([chs_in[2], chs_in[3]])

print("=== 1. DIAGNOSE OS=1 BURST AT FRAME 423448 (827*512 + 24) ===")
# Extract slice [422912..424448] (3 blocks around block 827) and test flavor=0 vs flavor=1, bs=512 vs bs=256!
s_sl = hf_in[422912*2 : 424448*2]
for fl in [0, 1]:
    ov = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, fl)]
    r512 = oracle.run_box("ControlFreakHF", s_sl, 2, block_size=512, overrides=ov)
    r256 = oracle.run_box("ControlFreakHF", s_sl, 2, block_size=256, overrides=ov)
    p512 = Stage09ControlFreak.from_introspect("ControlFreakHF", enable_limiter=0, deesser_strength=0.0, sat_flavor=fl).process_interleaved(s_sl, 2, block_size=512)
    print(f"  slice [422912..424448] flavor={fl}:")
    print("    oracle 512 vs 256:", oracle.fmt_cmp("", oracle.compare_f32(r512, r256)))
    print("    oracle vs pred512:", oracle.fmt_cmp("", oracle.compare_f32(r512, p512)))

# Also check loud multi-tone os=1 with flavor=0 vs flavor=1!
N_syn = 16384
loud = array.array("f", [0.0] * (N_syn * 2))
for i in range(N_syn):
    env = 0.05 if i < 2048 else (1.5 if i < 8192 else 0.3)
    vL = env * (0.5*math.sin(2*math.pi*211*i/48000) + 0.3*math.sin(2*math.pi*3117*i/48000) + 0.2*math.sin(2*math.pi*9973*i/48000))
    vR = env * (0.5*math.sin(2*math.pi*211*i/48000 + 0.7) + 0.3*math.sin(2*math.pi*3117*i/48000 - 0.5) + 0.2*math.sin(2*math.pi*9973*i/48000 + 1.1))
    loud[i*2] = vL; loud[i*2+1] = vR

print("\n=== 2. DIAGNOSE LOUD MULTI-TONE: OS=1 (flavor 0 vs 1) & DE-ESSER (detector order) ===")
for fl in [0, 1]:
    ov = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, fl)]
    r = oracle.run_box("ControlFreakHF", loud, 2, block_size=512, overrides=ov)
    p = Stage09ControlFreak.from_introspect("ControlFreakHF", enable_limiter=0, deesser_strength=0.0, sat_flavor=fl).process_interleaved(loud, 2, block_size=512)
    print(f"  loud os=1 flavor={fl}:", oracle.fmt_cmp("", oracle.compare_f32(r, p)))
    if fl == 1:
        wi = max(range(len(r)), key=lambda i: abs(r[i] - p[i]))
        print(f"    worst frame={wi//2} (mod 512 = {(wi//2)%512}): ref={r[wi]:+.7f} pred={p[wi]:+.7f} diff={r[wi]-p[wi]:+.3e}")
        # Check diff at frame 2048..2080
        for f in [2048, 2060, 2070, 2071, 2072, 2073, 2074, 2080, 4000]:
            print(f"      f={f}: ref={r[f*2]:+.7f} pred={p[f*2]:+.7f} diff={r[f*2]-p[f*2]:+.3e}")

# Check loud multi-tone de=12 os=0 worst frame!
ov_de = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 1, 0)]
r_de = oracle.run_box("ControlFreakHF", loud, 2, block_size=512, overrides=ov_de)
p_de = Stage09ControlFreak.from_introspect("ControlFreakHF", enable_limiter=0, os_mode=0).process_interleaved(loud, 2, block_size=512)
wi = max(range(len(r_de)), key=lambda i: abs(r_de[i] - p_de[i]))
print(f"\n  loud os=0 de=12 worst frame={wi//2}: ref={r_de[wi]:+.7f} pred={p_de[wi]:+.7f} diff={r_de[wi]-p_de[wi]:+.3e}")

print("\n=== 3. DIAGNOSE LOUD MULTI-TONE TP=1 (first diff around frame 2050!) ===")
ov_tp1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)]
r_tp1 = oracle.run_box("ControlFreakLF", loud, 2, block_size=512, overrides=ov_tp1)
p_tp1 = Stage09ControlFreak.from_introspect("ControlFreakLF", enable_sat=0, true_peak=1).process_interleaved(loud, 2, block_size=512)
for f in range(2046, 2080):
    if abs(loud[(f-24)*2]) > 1e-4:
        g_ref = r_tp1[f*2] / loud[(f-24)*2]
        g_pred = p_tp1[f*2] / loud[(f-24)*2]
        print(f"  f={f:4d}: |in[f]|={max(abs(loud[f*2]),abs(loud[f*2+1])):.5f} g_ref={g_ref:.7f} g_pred={g_pred:.7f} diff={g_ref-g_pred:+.6f}")
