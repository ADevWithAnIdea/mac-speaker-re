import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
hf_in = oracle.interleave([chs[2], chs[3]])
box_hf = "ControlFreakHF"
c1 = u2f(0x3f818043)
c3 = u2f(0x3e1d1a7f)

# Wait: what IS in blocks 170..195 of hf_in?! Print max(|L|), max(|R|), rms_L, rms_R!
print("=== Inspect blocks 175..192 of hf_in ===")
for b in range(175, 193):
    f0 = b * 512
    pkL = max(abs(chs[2][f0+i]) for i in range(512))
    pkR = max(abs(chs[3][f0+i]) for i in range(512))
    print(f"  blk {b:3d}: pkL={pkL:.4e}  pkR={pkR:.4e}")

# TEST: run oracle on blocks 180..192 ONLY (13 blocks, preceded by 6 blocks of exact 0.0 so det_D starts near -56 dB, wait: 100 blocks of exact 0.0 -> det_D = -120 dB!)
# Wait: compare full system_sounds blk 187 against [100 blocks of 0.0 + blocks 180..192]!
# Better: test 20 blocks of 0.0 + blocks 180..192 vs [blocks 0..192]!
sub1 = array.array("f", [0.0] * (180 * 1024)) + hf_in[180*1024 : 193*1024]
sub2 = hf_in[0 : 193*1024]
r1 = oracle.run_box(box_hf, sub1, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
r2 = oracle.run_box(box_hf, sub2, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
nd187 = sum(1 for i in range(187*1024, 188*1024) if r1[i] != r2[i])
nd188 = sum(1 for i in range(188*1024, 189*1024) if r1[i] != r2[i])
print(f"\nZeroing blocks 0..179 -> blk 187 diffs={nd187}, blk 188 diffs={nd188}")

# NOW zero blocks 180..185 too? Wait: check with 100 blocks of 0.0 + blk 180..192, AND check blk 187 with R = L (symmetrized)!
# Wait: check if our vDSP_biquadm(3, 2) matches oracle on SYMMETRIZED (L_copy, L_copy) of blocks 0..192!!
hf_sym = oracle.interleave([chs[2][:193*512], chs[2][:193*512]])
r_sym = oracle.run_box(box_hf, hf_sym, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
# Save r_sym and hf_sym to scratch so C can compare!
scratch = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk")
(scratch / "hf_sym_193.f32").write_bytes(hf_sym.tobytes())
(scratch / "ref_sym_193.f32").write_bytes(r_sym.tobytes())
print("Saved hf_sym_193.f32 and ref_sym_193.f32!")
