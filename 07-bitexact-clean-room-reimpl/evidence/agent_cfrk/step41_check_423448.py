"""Step 41: Check 1x h_id * hf_in at frame 423448 to pinpoint the 5.15e-5 diff in OS=1!"""
import array
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

# Get exact h_id from impulse at pos=100
imp = array.array("f", [0.0] * (512 * 2)); imp[100*2] = 1.0
ov_id = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0)]
oid = oracle.run_box("ControlFreakHF", imp, 2, block_size=512, overrides=ov_id)
h_id = [oid[i*2] for i in range(100, 149)]

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
hf_in = oracle.interleave([chs_in[2], chs_in[3]])
ref_f0 = oracle.run_box("ControlFreakHF", hf_in, 2, block_size=512, overrides=ov_id)

# Compare 1x h_id convolution vs ref_f0 around frame 423448!
print("Compare 1x h_id * hf_in vs oracle ref_f0 around frame 423448:")
for f in range(423442, 423455):
    conv_val = sum(chs_in[2][f - k] * h_id[k] for k in range(49))
    print(f"  f={f:6d}: ref={ref_f0[f*2]:+.8f}  1x_h_id={conv_val:+.8f}  diff={ref_f0[f*2]-conv_val:+.3e}")

# Also check if ref_f0 has ANY error vs 1x h_id across ALL 613,134 frames (sample every 100 or around 423448 and 95762)!
print("\nCompare 1x h_id * hf_in vs oracle ref_f0 around frame 95762:")
for f in range(95758, 95768):
    conv_val = sum(chs_in[2][f - k] * h_id[k] for k in range(49))
    print(f"  f={f:6d}: ref={ref_f0[f*2]:+.8f}  1x_h_id={conv_val:+.8f}  diff={ref_f0[f*2]-conv_val:+.3e}")

# Check hf_in[423400..423460] vs hf_in[423424] — is there an impulse or step or high-freq glitch?!
print("\nCheck max |in[f] - in[f-1]| around 423400..423460:")
for f in range(423420, 423435):
    print(f"  f={f}: inL={chs_in[2][f]:+.8f}  d1={chs_in[2][f]-chs_in[2][f-1]:+.8f}")
