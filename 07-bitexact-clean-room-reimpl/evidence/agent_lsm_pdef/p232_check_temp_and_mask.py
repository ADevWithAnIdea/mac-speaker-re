import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
params = oracle.get_box_params("AID37_general", "LSM")
ov_tmp = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
          ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0)]

# 1. Tweeter 4kHz@0.25: why did it go 39.71 -> 36.90?
Nt_tw = int(6.0 * SR)
xtt = array.array("f", [0.0] * (Nt_tw * 4))
for i in range(Nt_tw):
    xtt[i*4 + 0] = 0.01 * math.sin(2.0 * math.pi * 1000.0 * i / SR)
    xtt[i*4 + 2] = (0.25 if i < int(3.0 * SR) else 0.01) * math.sin(2.0 * math.pi * 4000.0 * i / SR)
yo = oracle.deinterleave(oracle.run_box("LSM", xtt, 4, block_size=512, protection="default", overrides=ov_tmp), 4)[2]
yu = oracle.deinterleave(oracle.run_box("LSM", xtt, 4, block_size=512, protection="off", overrides=[("LSM", 1048587, 0.0)]), 4)[2]
ym = oracle.deinterleave(Stage10bLSMPdef.from_lsm_params(params, overrides=ov_tmp).process_interleaved(xtt, 4, block_size=512), 4)[2]
print("=== Tweeter 4kHz@0.25 around b=183..188 and b=388..400 ===")
for b in list(range(183, 188)) + list(range(388, 400)):
    i0, i1 = b*256, (b+1)*256
    ru = math.sqrt(sum(yu[k]**2 for k in range(i0,i1))/256)
    print(f"  b={b:3d}: g_or={math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/256)/ru:.5f}  g_my={math.sqrt(sum(ym[k]**2 for k in range(i0,i1))/256)/ru:.5f}")

# 2. Woofer 1kHz@0.85: check b=212..218 and b=590..615!
Nt_wf = int(8.0 * SR)
xtw = array.array("f", [0.0] * (Nt_wf * 4))
for i in range(Nt_wf):
    xtw[i*4 + 0] = (0.85 if i < int(6.0 * SR) else 0.05) * math.sin(2.0 * math.pi * 1000.0 * i / SR)
    xtw[i*4 + 2] = 0.01 * math.sin(2.0 * math.pi * 4000.0 * i / SR)
yo_w = oracle.deinterleave(oracle.run_box("LSM", xtw, 4, block_size=512, protection="default", overrides=ov_tmp), 4)[0]
yu_w = oracle.deinterleave(oracle.run_box("LSM", xtw, 4, block_size=512, protection="off", overrides=[("LSM", 1048587, 0.0)]), 4)[0]
ym_w = oracle.deinterleave(Stage10bLSMPdef.from_lsm_params(params, overrides=ov_tmp).process_interleaved(xtw, 4, block_size=512), 4)[0]
print("\n=== Woofer 1kHz@0.85 around b=158..162, b=212..218, b=590..615 ===")
for b in list(range(158, 162)) + list(range(212, 218)) + [590, 595, 598, 600, 604, 608, 610, 614]:
    i0, i1 = b*256, (b+1)*256
    ru = math.sqrt(sum(yu_w[k]**2 for k in range(i0,i1))/256)
    print(f"  b={b:3d}: g_or={math.sqrt(sum(yo_w[k]**2 for k in range(i0,i1))/256)/ru:.5f}  g_my={math.sqrt(sum(ym_w[k]**2 for k in range(i0,i1))/256)/ru:.5f}")
