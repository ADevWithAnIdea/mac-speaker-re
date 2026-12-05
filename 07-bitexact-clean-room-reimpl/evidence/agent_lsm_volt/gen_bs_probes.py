import array
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_lsm_volt")

# 1. Read first 512 frames of system_sounds (2 ch)
in_all = oracle.read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/00_in.f32")
# Use 1000 frames (non-multiple of 8, 4, 512!) so we test both full blocks and partial last block!
# Note: 352-sample delay means signal starts at frame 352; 1024+7 = 1031 frames gives plenty of signal AND tail=7!
in_1031 = in_all[:1031 * 2]
oracle.write_f32(SCRATCH / "in_1031.f32", in_1031)

for bs in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 512]:
    out = oracle.run_box("LSM", in_1031, in_ch=2, mvsc=0.75, block_size=bs, protection="off", pilot="off")
    ch0 = out[0::4]
    oracle.write_f32(SCRATCH / f"lsm_1031_bs{bs}.f32", ch0)
    print(f"Generated lsm_1031_bs{bs}.f32 ({len(ch0)} frames)")

# 2. Also probe the exact -0.0 vs +0.0 case!
# Wait: we can trigger subnormal z1, z2 by feeding a tiny impulse at frame 0 (which arrives at frame 352)
# and letting it decay, OR feeding a single subnormal! Let's feed a tiny impulse of 1e-42 at frame 0, then x[4]=0 vs x[4]=-1.0 vs x[4]=+1.0!
# Better: feed in[0] = 2^-135 (arrives at frame 352, decays to subnormal!) and check bs=4 vs bs=8!
imp_tiny = array.array("f", [0.0] * (1024 * 2))
imp_tiny[0] = 1e-42
for bs in [4, 8]:
    out = oracle.run_box("LSM", imp_tiny, in_ch=2, mvsc=0.75, block_size=bs, protection="off", pilot="off")
    ch0 = out[0::4]
    oracle.write_f32(SCRATCH / f"lsm_tiny_bs{bs}.f32", ch0)
    negz = [i for i, v in enumerate(ch0) if struct.unpack("I", struct.pack("f", v))[0] == 0x80000000]
    print(f"tiny impulse bs={bs}: count(-0.0) = {len(negz)}, first few={negz[:10]}")
