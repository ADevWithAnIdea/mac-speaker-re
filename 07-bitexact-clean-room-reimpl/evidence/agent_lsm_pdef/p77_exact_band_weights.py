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

# Test 1: Sweep BandCenter1 (pid 1058834) from 350 to 460 Hz on PeakOnly 2-tone (450+900 Hz, start=256)
# AND on 400 Hz Burst! If continuous, output changes smoothly; if quantized to 150 Hz, it jumps at 375 Hz!
N = 4096
xt = array('f', [0.0]*(4*N))
for i in range(256, N):
    env = min(1.0, (i - 256) / 500.0)
    xt[4*i] = env * (0.9 * math.sin(2*math.pi*450.0*(i-256)/fs) + 0.7 * math.sin(2*math.pi*900.0*(i-256)/fs))

print("=== Test 1: Sweep BandCenter1 (pid 1058834) on 450+900 Hz ===")
for bc1 in [350.0, 370.0, 380.0, 400.0, 420.0, 450.0]:
    ov = ov_pk + [("LSM", 1058834, bc1)]
    yo = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov).process_interleaved(xt, in_ch=4, block_size=256)[0::4]
    num = sum(r*r for r in yo)
    den = sum((r-p)*(r-p) for r,p in zip(yo, yp))
    print(f"  BC1={bc1:5.1f} Hz: y_or[2000]={yo[2000]:+.7f}  y_pr[2000]={yp[2000]:+.7f}  SNR={10*math.log10(num/den):6.2f} dB  max_abs={max(abs(r-p) for r,p in zip(yo,yp)):.4e}")

# Test 2: Directly measure W_1[k] and W_2[k] at k=0..15 by isolating Band 1!
# Put PeakOnly with BandCenter = [150, 400, 600, 900, 2000] and a single 400 Hz sine @ 1.4 (only cuts Band 1? Or Band 1+2?)
# Even cleaner: set BandCenter = [150, 400, 1200, 1800, 2400], then drive 400 Hz @ 1.4 (purely in Band 1!)
# AND check continuous raised-cosine vs continuous linear vs log-frequency!
print("\n=== Test 2: Set BandCenter1 = 450 Hz (exact bin 3!) on 450+900 Hz and 400Hz Burst! ===")
ov_450 = ov_pk + [("LSM", 1058833, 150.0), ("LSM", 1058834, 450.0), ("LSM", 1058835, 600.0), ("LSM", 1058836, 900.0), ("LSM", 1058837, 1950.0)]
yo = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_450)[0::4]
yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_450).process_interleaved(xt, in_ch=4, block_size=256)[0::4]
num = sum(r*r for r in yo)
den = sum((r-p)*(r-p) for r,p in zip(yo, yp))
print(f"  Exact-bin BC=[150,450,600,900,1950] on 450+900 Hz: SNR={10*math.log10(num/den):.2f} dB  max_abs={max(abs(r-p) for r,p in zip(yo,yp)):.4e}")

# Test 3: Measure EXACT W_b(k*150 Hz) for default BC=[160,400,600,900,2000] by driving VelOnly with 1-band saturated?
# Better: drive PeakOnly with a 4000 Hz tone @ 1.4 (ONLY Band 4 cut to g4 = 0.69!) + probe tones at k*150 Hz?
# Wait: for Band 1 vs Band 2, put PeakOnly with 150 Hz @ 1.4 (ONLY Band 0 cut to g0 = 0.69!) + probe at 150, 300, 450 Hz!
# That gives W_0(150), W_0(300), W_0(450) directly to 6 digits!
print("\n=== Test 3: Direct measurement of W_0(f) at f=150, 225, 300, 375, 450 Hz via PeakOnly 50 Hz @ 1.4 ===")
N3 = 8192
for fprobe in [150.0, 225.0, 300.0, 375.0, 450.0]:
    xp = array('f', [0.0]*(4*N3))
    for i in range(512, N3):
        xp[4*i] = 1.4 * math.sin(2*math.pi*50.0*i/fs) + 0.005 * math.sin(2*math.pi*fprobe*i/fs)
    yu = oracle.run_box("LSM", xp, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])[0::4]
    yo = oracle.run_box("LSM", xp, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_pk)[0::4]
    def demod1(sig, f):
        re = im = 0.0
        M = 4096
        for k in range(M):
            i = 4096 + k
            w = 0.5*(1.0 - math.cos(2*math.pi*k/M))
            ph = 2*math.pi*f*i/fs
            re += w * sig[i] * math.cos(ph)
            im += w * sig[i] * math.sin(ph)
        return re, im
    ru0, iu0 = demod1(yu, 50.0); ro0, io0 = demod1(yo, 50.0)
    g0 = (ro0*ru0 + io0*iu0) / (ru0*ru0 + iu0*iu0)
    ru, iu = demod1(yu, fprobe); ro, io = demod1(yo, fprobe)
    gf = (ro*ru + io*iu) / (ru*ru + iu*iu)
    w0 = (1.0 - gf) / (1.0 - g0)
    # Compare candidates:
    # (a) rounded ks=[1,3]: W0[2]=0.5
    # (b) continuous lin freq raised-cosine between 160 and 400:
    t_lin = min(1.0, max(0.0, (fprobe - 160.0) / (400.0 - 160.0)))
    w_rc_lin = 0.5*(1.0 + math.cos(math.pi * t_lin))
    t_log = min(1.0, max(0.0, math.log(fprobe/160.0) / math.log(400.0/160.0)))
    w_rc_log = 0.5*(1.0 + math.cos(math.pi * t_log))
    print(f"  f={fprobe:5.1f} Hz: g0={g0:.6f} W0_oracle={w0:+.6f} | rc_lin={w_rc_lin:.6f} rc_log={w_rc_log:.6f}")

# Test 4: Direct measurement of W_4(f) at f=900, 1200, 1500, 1800, 1950, 2100 Hz via PeakOnly 6000 Hz @ 1.4!
print("\n=== Test 4: Direct measurement of W_4(f) at f=900..2100 Hz via PeakOnly 6000 Hz @ 1.4 ===")
for fprobe in [900.0, 1200.0, 1500.0, 1800.0, 1950.0, 2100.0]:
    xp = array('f', [0.0]*(4*N3))
    for i in range(512, N3):
        xp[4*i] = 1.4 * math.sin(2*math.pi*6000.0*i/fs) + 0.005 * math.sin(2*math.pi*fprobe*i/fs)
    yu = oracle.run_box("LSM", xp, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])[0::4]
    yo = oracle.run_box("LSM", xp, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_pk)[0::4]
    ru4, iu4 = demod1(yu, 6000.0); ro4, io4 = demod1(yo, 6000.0)
    g4 = (ro4*ru4 + io4*iu4) / (ru4*ru4 + iu4*iu4)
    ru, iu = demod1(yu, fprobe); ro, io = demod1(yo, fprobe)
    gf = (ro*ru + io*iu) / (ru*ru + iu*iu)
    w4 = (1.0 - gf) / (1.0 - g4)
    t_lin = min(1.0, max(0.0, (fprobe - 900.0) / (2000.0 - 900.0)))
    w_rc_lin = 0.5*(1.0 - math.cos(math.pi * t_lin))
    t_log = min(1.0, max(0.0, math.log(fprobe/900.0) / math.log(2000.0/900.0)))
    w_rc_log = 0.5*(1.0 - math.cos(math.pi * t_log))
    print(f"  f={fprobe:6.1f} Hz: g4={g4:.6f} W4_oracle={w4:+.6f} | rc_lin={w_rc_lin:.6f} rc_log={w_rc_log:.6f}")
