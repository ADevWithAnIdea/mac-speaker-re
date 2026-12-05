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

# Test PURE 6000 Hz (Band 4) and PURE 80 Hz (Band 0) and PURE 400 Hz (Band 1) and PURE 600 Hz (Band 2) and PURE 900 Hz (Band 3)
# Put amp=0.5 for i<1792, then amp=1.4 for i>=1792 -> appears at output i=2144 (blk 8, k=96),
# OR amp=0.5 for i<1856, amp=1.4 for i>=1856 -> output i=2208 (blk 8, k=160)!
# Wait: then in blk 8 (2048..2303), for k=0..159 the output signal is a steady 0.5 sine (except pre-ring),
# and for k=160..255 it is a steady 1.4 sine!
# Even cleaner: amp=0.5 for i<1920, then amp=1.4 at i=1920..2175 (so step is at output i=2272 = blk 8, k=224!)
# Actually, let's check our ramp_lut on 6000 Hz vs 220 Hz ramped up first!
N = 4096
for freq in [80.0, 220.0, 400.0, 600.0, 900.0, 3000.0, 6000.0]:
    xt = array('f', [0.0]*(4*N))
    for i in range(N):
        env = min(1.0, i / 500.0)
        xt[4*i] = env * 1.4 * math.sin(2*math.pi*freq*i/fs)
    yu = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off",
                        overrides=[("LSM", 1048587, 0.0)])[0::4]
    yo = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_pk)[0::4]
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk)
    yp = st.process_interleaved(xt, in_ch=4, block_size=256)[0::4]
    # Find g_end at k=200..255
    pk_i = max(range(512+160, 768), key=lambda i: abs(yu[i]))
    g_end_o = yo[pk_i] / yu[pk_i]
    g_end_p = yp[pk_i] / yu[pk_i]
    # Print w_or(k) = (1 - yo/yu) / (1 - g_end) vs w_pr(k) at k near 40, 80, 120 where |yu| is large
    pts = []
    for k0 in [20, 40, 60, 80, 100, 120, 140]:
        # pick best k in [k0-8, k0+8] with largest |yu|
        bk = max(range(max(1, k0-8), min(159, k0+9)), key=lambda k: abs(yu[512+k]))
        go = yo[512+bk] / yu[512+bk]
        gp = yp[512+bk] / yu[512+bk]
        wo = (1.0 - go) / (1.0 - g_end_o)
        wp = (1.0 - gp) / (1.0 - g_end_p)
        pts.append(f"k={bk:3d}:wo={wo:.4f}/wp={wp:.4f}")
    print(f"f={freq:6.1f} g_end=({g_end_o:.5f},{g_end_p:.5f}) | " + " ".join(pts))

# Also test PURE 6000 Hz vs 80 Hz with CONSTANT amp=0.5 then a SINGLE 1-sample spike of 2.0 at i=1900 (output i=2252 = blk 8, k=204)!
print("\n=== CLEANEST POSSIBLE PROBE: constant 0.5 sine + single 2.0 impulse in Band 0 vs Band 4 ===")
# Wait: for Band 0, a 2.0 step at i=1900; for Band 4, 6000 Hz @ 0.5 everywhere + burst @ 1.5 at i=1888..1952 (output i=2240..2304 = blk 8, k=192..255)
for freq in [80.0, 400.0, 600.0, 900.0, 6000.0]:
    xt = array('f', [0.0]*(4*N))
    for i in range(N):
        amp = 1.5 if 1888 <= i < 1952 else 0.5
        xt[4*i] = amp * math.sin(2*math.pi*freq*i/fs)
    yu = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off",
                        overrides=[("LSM", 1048587, 0.0)])[0::4]
    yo = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_pk)[0::4]
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk)
    yp = st.process_interleaved(xt, in_ch=4, block_size=256)[0::4]
    # Check blk 8 (2048..2303)
    e8 = max(abs(yo[i]-yp[i]) for i in range(2048, 2304))
    e8_ramp = max(abs(yo[i]-yp[i]) for i in range(2048, 2048+160))
    e8_hold = max(abs(yo[i]-yp[i]) for i in range(2048+160, 2304))
    print(f"Burst f={freq:6.1f}: blk8_ramp_err={e8_ramp:.5e}  blk8_hold_err={e8_hold:.5e}")
    # Print w_or vs w_pr at k=20,40,60,80,100,120,140
    pk_i = max(range(2048+160, 2304), key=lambda i: abs(yu[i]))
    g_end_o = yo[pk_i] / yu[pk_i]
    g_end_p = yp[pk_i] / yu[pk_i]
    pts = []
    for k0 in [16, 40, 64, 80, 96, 120, 144]:
        bk = max(range(max(1, k0-6), min(159, k0+7)), key=lambda k: abs(yu[2048+k]))
        go = yo[2048+bk] / yu[2048+bk]
        gp = yp[2048+bk] / yu[2048+bk]
        wo = (1.0 - go) / (1.0 - g_end_o)
        wp = (1.0 - gp) / (1.0 - g_end_p)
        pts.append(f"k={bk:3d}:{wo:.4f}/{wp:.4f}")
    print(f"   g_end=({g_end_o:.5f},{g_end_p:.5f}) " + " ".join(pts))
