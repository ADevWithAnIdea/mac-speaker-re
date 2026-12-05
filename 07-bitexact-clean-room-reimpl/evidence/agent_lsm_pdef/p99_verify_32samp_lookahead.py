import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
ov_v = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
]

# 1. Sweep SpeakerResponseLookAhead (pid 1048592) = 0, 16, 32, 64 samples on 4000 Hz & 150 Hz VelOnly!
N = 8192
for freq, amp in [(4000.0, 2.5), (150.0, 1.5), (521.0, 0.45)]:
    x = array('f', [0.0]*(4*N))
    for i in range(512, N):
        env = min(1.0, (i - 512) / 500.0)
        x[4*i] = env * amp * math.sin(2*math.pi*freq*(i - 512)/fs)
    print(f"\n=== f={freq} Hz (@{amp}): Sweep SpeakerResponseLookAhead (pid 1048592) ===")
    for la_samp in [0, 16, 32, 64]:
        la_ms = la_samp * 1000.0 / fs
        ov = ov_v + [("LSM", 1048592, la_ms)]
        # Also get Poff with same lookahead to check latency!
        yu = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off",
                            overrides=[("LSM", 1048587, 0.0), ("LSM", 1048592, la_ms)])[0::4]
        yo = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                            overrides=ov)[0::4]
        gs = []
        for blk in range(16, 22):
            i0 = blk*256
            pk = max(range(i0+160, i0+256), key=lambda i: abs(yu[i]))
            gs.append(yo[pk] / yu[pk])
        print(f"  LA={la_samp:2d} samp ({la_ms:.4f}ms): g_or[b16..21] = " + " ".join(f"{g:.6f}" for g in gs))

# 2. Check exact total latency of Oracle Poff when LA = 0 vs 32 vs 64!
print("\n=== Check Oracle Poff delay for LA = 0, 32, 64 ===")
xi = array('f', [0.0]*(4*2048))
xi[500*4] = 1.0
for la_samp in [0, 32, 64]:
    la_ms = la_samp * 1000.0 / fs
    yo = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off",
                        overrides=[("LSM", 1048587, 0.0), ("LSM", 1048592, la_ms)])[0::4]
    pk = max(range(2048), key=lambda i: abs(yo[i]))
    print(f"  LA={la_samp:2d}: impulse delay = {pk - 500} samples")

# 3. Check 4000 Hz VelOnly with LA=32 (default): check exact timing of a SINGLE 4000 Hz burst (32 samples wide)
#    to find the EXACT start and end indices of the VelOnly peak detection window!!
print("\n=== Exact VelOnly peak detection window boundaries (impulse position sweep around chunk boundary!) ===")
# Put a 1-sample impulse (amp = 1.0) at input index i_imp = 2048 + d for d = -40..+40,
# and check WHICH chunk (blk 7, 8, or 9) triggers VelOnly vs PeakOnly!
for mode, ov_m in [
    ("PeakOnly", [("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0), ("LSM", 1048590, 0.0)]),
    ("VelOnly ", ov_v),
]:
    trig_blks = []
    for d in [-34, -33, -32, -31, -1, 0, 1, 31, 32, 33]:
        xi = array('f', [0.0]*(4*4096))
        xi[(2048 + d)*4] = 2.0
        yu = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])[0::4]
        yo = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_m)[0::4]
        # Find first block where |yo - yu| > 1e-6
        fb = -1
        for b in range(16):
            if max(abs(yo[i]-yu[i]) for i in range(b*256, (b+1)*256)) > 1e-6:
                fb = b; break
        trig_blks.append(f"d={d:+3d}:b{fb}")
    print(f"  {mode}: " + "  ".join(trig_blks))
