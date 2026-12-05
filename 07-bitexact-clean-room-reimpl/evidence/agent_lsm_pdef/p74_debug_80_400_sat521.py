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

# 1) Compare 80 Hz ramped up (blk 2 err = 2.9e-3) vs 80 Hz Burst (blk 8 err = 1.5e-7)!
# Shift ramped up to start at i = 1536 instead of i = 0!
N = 4096
for label, start_i in [("ramp@0", 0), ("ramp@1536", 1536)]:
    xt = array('f', [0.0]*(4*N))
    for i in range(start_i, N):
        env = min(1.0, (i - start_i) / 500.0)
        xt[4*i] = env * 1.4 * math.sin(2*math.pi*80.0*(i - start_i)/fs)
    yo = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_pk)[0::4]
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk)
    yp = st.process_interleaved(xt, in_ch=4, block_size=256)[0::4]
    b0 = start_i // 256
    errs = [max(abs(yo[i]-yp[i]) for i in range((b0+db)*256, (b0+db+1)*256)) for db in range(1, 5)]
    print(f"80Hz {label:10s}: blk+1..+4 max_err = " + "  ".join(f"{e:.3e}" for e in errs))

# 2) Check 80 Hz ramped up with FASTER/SLOWER ramp (ramp_len = 100, 300, 500, 1000) -> why did blk 2 fail?!
print("\n=== 80 Hz ramp_len sweep ===")
for rlen in [10, 100, 300, 500, 1000]:
    xt = array('f', [0.0]*(4*N))
    for i in range(N):
        env = min(1.0, i / float(rlen))
        xt[4*i] = env * 1.4 * math.sin(2*math.pi*80.0*i/fs)
    yo = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_pk)[0::4]
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk)
    yp = st.process_interleaved(xt, in_ch=4, block_size=256)[0::4]
    errs = [(b, max(abs(yo[i]-yp[i]) for i in range(b*256, (b+1)*256))) for b in range(1, 7)]
    print(f"  rlen={rlen:4d}: " + " ".join(f"b{b}={e:.2e}" for b, e in errs))

# 3) Measure EXACT filterbank transfer function |W_b(f)| for Band 1 (400 Hz) and Band 2 (600 Hz) via Burst!
# On Burst at 400 Hz, blk8_hold_err = 8.34e-4! Print y_o vs y_p in blk 8 and blk 9!
print("\n=== Burst 400 Hz blk 7,8,9,10 max_err & peak values ===")
xt = array('f', [0.0]*(4*N))
for i in range(N):
    amp = 1.5 if 1888 <= i < 1952 else 0.5
    xt[4*i] = amp * math.sin(2*math.pi*400.0*i/fs)
yu = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off",
                    overrides=[("LSM", 1048587, 0.0)])[0::4]
yo = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                    overrides=ov_pk)[0::4]
st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk)
yp = st.process_interleaved(xt, in_ch=4, block_size=256)[0::4]
for b in [7, 8, 9, 10]:
    i0 = b*256
    me = max(abs(yo[i]-yp[i]) for i in range(i0, i0+256))
    mi = max(range(i0, i0+256), key=lambda i: abs(yo[i]-yp[i]))
    print(f"  400Hz Burst blk {b}: max_err={me:.5e} @k={mi-i0:3d} (yu={yu[mi]:+.5f}, yo={yo[mi]:+.5f}, yp={yp[mi]:+.5f})")

# 4) Measure EXACT filterbank frequency response W_b(f) directly from Oracle!
# Drive VelOnly with Band 2 saturated (521 Hz @ 0.45, MaxVelAtten=12dB) + tiny probe sine at f = 50..2000 Hz!
# Since ONLY Band 2 is cut to g2 = 10^(-12/20) = 0.251189 and all other bands are 1.0,
# the measured transfer function at probe freq f is: G(f) = 1.0 - (1.0 - g2) * W_2(f)!!
# Wait: compare W_2_oracle(f) vs W_2_stage10b(f) across f = 100..1500 Hz!!
print("\n=== EXACT ORACLE FILTERBANK W_2(f) vs STAGE10B W_2(f) (50..1500 Hz) ===")
ov_v12 = [
    ("LSM", 1048583, 0.0), ("LSM", 1048581, 0.0),
    ("LSM", 1048582, 1.0), ("LSM", 1048580, 0.0),
    ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 12.0),
]
g2_min = 10.0**(-12.0/20.0)
N3 = 16384
# Use steady block [12288..16384] (blk 48..63, fully settled!)
for fprobe in [100, 160, 250, 350, 400, 450, 500, 550, 600, 700, 800, 900, 1100, 1400]:
    xp = array('f', [0.0]*(4*N3))
    for i in range(N3):
        xp[4*i] = 0.45*math.sin(2*math.pi*521.0*i/fs) + 0.005*math.sin(2*math.pi*fprobe*i/fs)
    yu = oracle.run_box("LSM", xp, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off",
                        overrides=[("LSM", 1048587, 0.0)])[0::4]
    yo = oracle.run_box("LSM", xp, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_v12)[0::4]
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_v12)
    yp = st.process_interleaved(xp, in_ch=4, block_size=256)[0::4]
    # Demod fprobe over [12288..16384] with Hann window
    def demod1(sig, f):
        re = im = 0.0
        M = 4096
        for k in range(M):
            i = 12288 + k
            w = 0.5*(1.0 - math.cos(2*math.pi*k/M))
            ph = 2*math.pi*f*i/fs
            re += w * sig[i] * math.cos(ph)
            im += w * sig[i] * math.sin(ph)
        return re, im
    ru, iu = demod1(yu, fprobe)
    ro, io = demod1(yo, fprobe)
    rp, ip = demod1(yp, fprobe)
    # complex ratio (ro+j*io)/(ru+j*iu) — real part (zero-phase!)
    d = ru*ru + iu*iu
    go = (ro*ru + io*iu) / d
    gp = (rp*ru + ip*iu) / d
    wo = (1.0 - go) / (1.0 - g2_min)
    wp = (1.0 - gp) / (1.0 - g2_min)
    print(f"  f={fprobe:4d} Hz: W2_or={wo:+.6f}  W2_pr={wp:+.6f}  diff={wo-wp:+.6f}")
