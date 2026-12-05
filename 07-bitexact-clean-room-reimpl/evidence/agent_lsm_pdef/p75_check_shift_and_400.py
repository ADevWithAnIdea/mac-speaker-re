import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0

ov_pk = [
    ("LSM", 1048583, 0.0), ("LSM", 1048581, 0.0),
    ("LSM", 1048582, 0.0), ("LSM", 1048580, 1.0),
    ("LSM", 1048584, 0.0), ("LSM", 1048590, 0.0),
    ("LSM", 1048587, 0.0),
]

N = 4096
def make_ramp(start_i):
    xt = array('f', [0.0]*(4*N))
    for i in range(start_i, N):
        env = min(1.0, (i - start_i) / 500.0)
        xt[4*i] = env * 1.4 * math.sin(2*math.pi*80.0*(i - start_i)/fs)
    return xt

x0 = make_ramp(0)
x6 = make_ramp(1536)
yo0 = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_pk)[0::4]
yo6 = oracle.run_box("LSM", x6, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_pk)[0::4]
yp0 = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk).process_interleaved(x0, in_ch=4, block_size=256)[0::4]
yp6 = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk).process_interleaved(x6, in_ch=4, block_size=256)[0::4]

print("=== 1. Shift invariance check (ramp@0 vs ramp@1536) ===")
print("Oracle shift diff blk2 vs blk8:", max(abs(yo0[512+k] - yo6[2048+k]) for k in range(256)))
print("Stage10b shift diff blk2 vs blk8:", max(abs(yp0[512+k] - yp6[2048+k]) for k in range(256)))
print("yo0 vs yp0 blk2:", max(abs(yo0[512+k] - yp0[512+k]) for k in range(256)))
print("yo6 vs yp6 blk8:", max(abs(yo6[2048+k] - yp6[2048+k]) for k in range(256)))

# Check start_i = 0, 256, 512, 768, 1024, 1280, 1536!
for s in [0, 256, 512, 768, 1024]:
    xs = make_ramp(s)
    yos = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_pk)[0::4]
    yps = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk).process_interleaved(xs, in_ch=4, block_size=256)[0::4]
    b = s//256 + 2
    print(f"  start={s:4d} (trig blk {b}): or_vs_pr={max(abs(yos[b*256+k]-yps[b*256+k]) for k in range(256)):.4e} | or_vs_or1536={max(abs(yos[b*256+k]-yo6[2048+k]) for k in range(256)):.4e}")
