import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages import stage10b_lsm_pdef as s10b

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
N = 8192

def snr_db(a, b):
    num = sum(v*v for v in a)
    den = sum((u-v)*(u-v) for u,v in zip(a,b))
    return 10*math.log10(num/den) if den > 0 else 999.0

# 1. Test VelOnly 521 Hz & 521+600 Hz with start=0 vs start=512!
ov_v = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
for name, freqs in [("521Hz@0.45", [(521.0, 0.45)]), ("521+600", [(521.0, 0.2), (600.0, 0.1)])]:
    for start in [0, 512]:
        x = array('f', [0.0]*(4*N))
        for i in range(start, N):
            x[4*i] = sum(a*math.sin(2*math.pi*f*(i-start)/fs) for f,a in freqs)
        yo = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
        yp = s10b.Stage10bLSMPdef.from_lsm_params(params, overrides=ov_v).process_interleaved(x, block_size=256)[0::4]
        ma = max(abs(a-b) for a,b in zip(yo, yp))
        print(f"VelOnly {name:10s} start={start:3d}: full SNR={snr_db(yo,yp):6.2f} dB  steady[4096:] SNR={snr_db(yo[4096:],yp[4096:]):6.2f} dB  max_abs={ma:.3e}")

# 2. Test DispOnly 80Hz@0.8 (lim=0.10mm): check LowBandReleaseTime (1048594) = 100ms vs 200ms vs FastRel=200ms!
x_d = array('f', [0.0]*(4*N))
for i in range(N): x_d[4*i] = 0.8 * math.sin(2*math.pi*80.0*i/fs)
for lbr in [100.0, 200.0, 50.0, -1.0]:
    ov_d = [("LSM",1048580,0.0),("LSM",1048581,1.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0),("LSM",1058818,1e-4),("LSM",1048594,lbr)]
    yo = oracle.run_box("LSM", x_d, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_d)[0::4]
    # compare yo with lbr=100 vs lbr=200!
    rms4 = math.sqrt(sum(v*v for v in yo[4*256:5*256])/256.0)
    print(f"DispOnly 80Hz Oracle LowBandRel={lbr:5.1f}: rms[b4]={rms4:.6f}")

# 3. Inspect PeakOnly 2-tone (start=0) b0, b1, b2 vs Oracle!
x_p = array('f', [0.0]*(4*N))
for i in range(N): x_p[4*i] = 0.9*math.sin(2*math.pi*450.0*i/fs) + 0.9*math.sin(2*math.pi*900.0*i/fs)
ov_p = [("LSM",1048580,1.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0),("LSM",1048590,0.0)]
yo = oracle.run_box("LSM", x_p, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_p)[0::4]
yp = s10b.Stage10bLSMPdef.from_lsm_params(params, overrides=ov_p).process_interleaved(x_p, block_size=256)[0::4]
print("\nPeakOnly 2-tone (start=0) per-block:")
for b in range(8):
    sl = slice(b*256, (b+1)*256)
    ma = max(abs(a-c) for a,c in zip(yo[sl], yp[sl]))
    ro = math.sqrt(sum(v*v for v in yo[sl])/256.0)
    rp = math.sqrt(sum(v*v for v in yp[sl])/256.0)
    print(f"  b{b}: max_abs={ma:.3e}  rms_or={ro:.5f}  rms_pr={rp:.5f}")
