"""Step 42: Quick polish check on (1) c1 exact double/2-mul value on tiny floats, (2) DeEsser on loud multi-tone,
(3) Check all other held-out clips (music_synth, speech, stepped_pink) on ControlFreakLF & ControlFreakHF!"""
import array
import math
import random
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage09_cfrk import Stage09ControlFreak

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

print("=== 1. TEST c1_f64 vs 2-MULTIPLY ON 512 TINY FLOATS ===")
rng = random.Random(123)
xs = [f32(rng.uniform(0.5, 1.0) * 2.0**-30) for _ in range(512)]
sig = array.array("f", [0.0] * (512 * 2))
for i, x in enumerate(xs):
    sig[i*2] = x; sig[i*2+1] = x
ov = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]
ref = oracle.run_box("ControlFreakLF", sig, 2, block_size=512, overrides=ov)

# Test f32(c1_f64 * x) for c1_f64 in [1.01172665..1.01172676]
best_f64 = (999, 0.0)
for k in range(100):
    c = 1.01172665 + k * 1e-9
    d = sum(1 for i, x in enumerate(xs) if f2u(f32(c * float(x))) != f2u(ref[i*2]))
    if d < best_f64[0]:
        best_f64 = (d, c)
print(f"  Best f64 c1*x: diffs={best_f64[0]}/512 at c1={best_f64[1]:.10f}")

# Test 2-multiply: (x * g_in) * g_out where g_in = 1.5 or 2/3 or sqrt(c1) or 10^(db/20)
# Wait: what is 1.0117267355? Notice in Step 20: min ratio = 1.0117265864, max = 1.0117268022 (spread = 2.16e-7 = 1.8 ULP!)
# That 1.8 ULP spread PROVES it is TWO float32 operations (two roundings!), NOT a single f64->f32 rounding (which has spread <= 1.0 ULP)!
# Check what 2 float32 ops give 0/512 diffs!
# Candidate: u = x * k; y = u * (1.5) or y = x + x * delta (delta ~ 0.011726737)
d0 = f2u(0.0117267370223999)
best_add = (999, None)
for dd in range(-20, 21):
    delta = u2f(d0 + dd)
    d = sum(1 for i, x in enumerate(xs) if f2u(f32(x + f32(delta * x))) != f2u(ref[i*2]))
    if d < best_add[0]:
        best_add = (d, (dd, hex(f2u(delta)), delta))
print(f"  Best x + delta*x: diffs={best_add[0]}/512, {best_add[1]}")

# Candidate: y = f32(f32(x * g1) * g2) with g1 = 10^(dB/20) for integer/half-integer dB!
for db in [-6.0, -3.0, -2.0, -1.0, 0.5, 1.0, 2.0, 3.0, 6.0]:
    g1 = f32(10.0 ** (db / 20.0))
    g2 = f32(1.0117267370 / g1)
    for dg2 in [-1, 0, 1]:
        g2t = u2f(f2u(g2) + dg2)
        d = sum(1 for i, x in enumerate(xs) if f2u(f32(f32(x * g1) * g2t)) != f2u(ref[i*2]))
        if d < 50:
            print(f"  (x * 10^({db:+.1f}/20)) * g2: diffs={d}/512 g1={hex(f2u(g1))} g2={hex(f2u(g2t))}")

print("\n=== 2. BENCHMARK ON MULTIPLE HELD-OUT AUDIO CLIPS (speech, music_synth, stepped_pink, system_sounds) ===")
for clip in ["speech_v100_Poff", "music_synth_v100_Poff", "stepped_pink_v100_Poff", "system_sounds_v100_Poff"]:
    cdir = oracle.CAPTURES_DIR / clip
    if not (cdir / "08_Tone3.f32").exists():
        continue
    t3 = oracle.read_f32(cdir / "08_Tone3.f32")
    cf = oracle.read_f32(cdir / "09_ControlFreak.f32")
    ci = oracle.deinterleave(t3, 4)
    cr = oracle.deinterleave(cf, 4)
    # Run first 65536 frames (or full for system_sounds)
    nf = len(ci[0]) if "system_sounds" in clip else min(65536, len(ci[0]))
    lfi = oracle.interleave([ci[0][:nf], ci[1][:nf]])
    hfi = oracle.interleave([ci[2][:nf], ci[3][:nf]])
    lfr = oracle.interleave([cr[0][:nf], cr[1][:nf]])
    hfr = oracle.interleave([cr[2][:nf], cr[3][:nf]])
    lfp = Stage09ControlFreak.from_introspect("ControlFreakLF").process_interleaved(lfi, 2, 512)
    hfp = Stage09ControlFreak.from_introspect("ControlFreakHF").process_interleaved(hfi, 2, 512)
    print(f"  [{clip} ({nf} frames)]")
    print("    " + oracle.fmt_cmp("ControlFreakLF", oracle.compare_f32(lfr, lfp)))
    print("    " + oracle.fmt_cmp("ControlFreakHF", oracle.compare_f32(hfr, hfp)))
