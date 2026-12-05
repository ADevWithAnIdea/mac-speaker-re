import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

box_hf = "ControlFreakHF"
box_lf = "ControlFreakLF"

print("================ 1. Probe DeEsser with flavor=0 (linear!) vs flavor=1 ================")
# Check what Saturation Flavor param id is!
info = oracle.load_introspect("AID37_general")
hf_info = next(b for b in info["boxes"] if b["name"] == box_hf)
for p in hf_info["params"]:
    print(f"  param {p['id']:2d}: {p['name']}")
flav_id = next(p["id"] for p in hf_info["params"] if p["name"] == "Saturation Flavor")

# Unit impulse at frame 100 in 1024-frame signal, check flavor=0,1,2 with os=0,de=12 and os=1,de=0!
N = 1024
imp = [0.0] * (N * 2)
imp[100 * 2] = 1.0
imp_arr = array.array("f", imp)

for flav in [0, 1]:
    o_de = oracle.run_box(box_hf, imp_arr, 2, block_size=512,
                          overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 12.0), (box_hf, flav_id, flav)])
    o_de1 = oracle.run_box(box_hf, imp_arr, 2, block_size=1,
                           overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 12.0), (box_hf, flav_id, flav)])
    print(f"  DeEsser flav={flav}: bs=512 vs bs=1 -> " + oracle.fmt_cmp("de", oracle.compare_f32(o_de, o_de1)))
    print(f"    y[100..105] = {[o_de[2*i] for i in range(100, 106)]}")

    o_os = oracle.run_box(box_hf, imp_arr, 2, block_size=512,
                          overrides=[(box_hf, 14, 0), (box_hf, 1, 1), (box_hf, 19, 0.0), (box_hf, flav_id, flav)])
    o_os1 = oracle.run_box(box_hf, imp_arr, 2, block_size=1,
                           overrides=[(box_hf, 14, 0), (box_hf, 1, 1), (box_hf, 19, 0.0), (box_hf, flav_id, flav)])
    print(f"  2x OS   flav={flav}: bs=512 vs bs=1 -> " + oracle.fmt_cmp("os", oracle.compare_f32(o_os, o_os1)))
    print(f"    y[120..128] = {[o_os[2*i] for i in range(120, 129)]}")

print("\n================ 2. Probe HF sat_only os=0 de=0 detector frequency response ================")
# Use a pure sine at frequency f_hz, amplitude 0.01 (so cubic u^3 = 1e-6 -> negligible? No, 1e-6 IS measurable! Use 1e-4? No, 1e-4 vs 1e-6 floor in rms_full!)
# Use amplitude 0.05 (rms_full = 0.03535, well above 1e-6, and u^3*c3 = 0.15*0.05^3 = 1.8e-5 -> easy to extract exact S_oracle from y = c1*x - c3*S^2*x^3!)
# Actually even simpler: run 64 blocks of 2-tone (200 Hz @ 0.5 + f_hz @ 0.02) so det_D settles into [-38, -32] dB (unclamped!)
# and compare ref vs our Stage09ControlFreak(enable_limiter=0, os_mode=0, deesser_strength=0)!
from stages.stage09_cfrk import Stage09ControlFreak
for f_hz in [3000, 5000, 7000, 10000, 13000, 16000, 20000]:
    M = 32 * 512
    L = array.array("f", [0.0] * (M * 2))
    # Amplitude of f_hz chosen so ratio is ~-35 dB -> ~0.018 * 0.5 = 0.009
    a_hi = 0.015 if 6000 <= f_hz <= 14000 else 0.15
    for i in range(M):
        v = 0.5 * math.sin(2.0 * math.pi * 200.0 * i / 48000.0) + a_hi * math.sin(2.0 * math.pi * f_hz * i / 48000.0)
        L[2*i] = v; L[2*i+1] = v
    ref = oracle.run_box(box_hf, L, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
    pred = Stage09ControlFreak.from_introspect(box_hf, enable_limiter=0, os_mode=0, deesser_strength=0.0).process_interleaved(L, 2, 512)
    print(f"  f={f_hz:5d} Hz: " + oracle.fmt_cmp("hf_det", oracle.compare_f32(ref, pred)))
