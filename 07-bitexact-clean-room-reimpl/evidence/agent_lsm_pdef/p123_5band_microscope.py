import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages import stage10b_lsm_pdef as s10b

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
N = 4096

# 1. DispOnly 80 Hz b2..b6: measure EXACT gain g0[t] sample-by-sample in Oracle vs Stage10b!
x_d = array('f', [0.0]*(4*N))
for i in range(N): x_d[4*i] = 0.8 * math.sin(2*math.pi*80.0*i/fs)
ov_d = [("LSM",1048580,0.0),("LSM",1048581,1.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0),("LSM",1058818,1e-4)]
yo_d = oracle.run_box("LSM", x_d, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_d)[0::4]
yp_d = s10b.Stage10bLSMPdef.from_lsm_params(params, overrides=ov_d).process_interleaved(x_d, block_size=256)[0::4]
ov_poff = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
yu_d = oracle.run_box("LSM", x_d, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_poff)[0::4]

print("=== DispOnly 80 Hz gain g_or vs g_pr on b2, b3, b4, b5 ===")
for b in [2, 3, 4, 5]:
    # sample at k where |yu_d| > 0.2
    pts = []
    for k in [0, 32, 64, 96, 128, 160, 192, 224, 255]:
        t = b*256+k
        if abs(yu_d[t]) > 0.1:
            pts.append(f"k={k:3d}:{yo_d[t]/yu_d[t]:.5f}/{yp_d[t]/yu_d[t]:.5f}")
    print(f"  b{b}: " + "  ".join(pts))

# 2. Measure EXACT per-band gains g[0..4] on b0, b1, b2 of PeakOnly 2-tone (start=0) AND VelOnly 521Hz!
# Use tiny orthogonal probes at 150, 450, 600, 900, 6000 Hz!
def probe_5bands(title, x_sig, ov, blks=[0, 1, 2, 3]):
    y0_or = oracle.run_box("LSM", x_sig, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    y0_pr = s10b.Stage10bLSMPdef.from_lsm_params(params, overrides=ov).process_interleaved(x_sig, block_size=256)[0::4]
    print(f"\n=== {title}: per-band gains (OR / PR) at k=240 ===")
    freqs = [150.0, 450.0, 600.0, 900.0, 6000.0]
    for b_idx, freq in enumerate(freqs):
        xc = array('f', x_sig); xs = array('f', x_sig)
        for i in range(N):
            w = 2*math.pi*freq*i/fs
            xc[4*i] += 1e-4*math.cos(w); xs[4*i] += 1e-4*math.sin(w)
        yc_o = oracle.run_box("LSM", xc, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        ys_o = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        yc_p = s10b.Stage10bLSMPdef.from_lsm_params(params, overrides=ov).process_interleaved(xc, block_size=256)[0::4]
        ys_p = s10b.Stage10bLSMPdef.from_lsm_params(params, overrides=ov).process_interleaved(xs, block_size=256)[0::4]
        row = []
        for blk in blks:
            t = blk*256 + 240
            w = 2*math.pi*freq*(t - 352)/fs
            go = ((yc_o[t]-y0_or[t])*math.cos(w) + (ys_o[t]-y0_or[t])*math.sin(w)) / 1e-4
            gp = ((yc_p[t]-y0_pr[t])*math.cos(w) + (ys_p[t]-y0_pr[t])*math.sin(w)) / 1e-4
            row.append(f"b{blk}:{go:.5f}/{gp:.5f}")
        print(f"  B{b_idx}({freq:4.0f}Hz): " + "  ".join(row))

x_p = array('f', [0.0]*(4*N))
for i in range(N): x_p[4*i] = 0.9*math.sin(2*math.pi*450.0*i/fs) + 0.9*math.sin(2*math.pi*900.0*i/fs)
ov_p = [("LSM",1048580,1.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0),("LSM",1048590,0.0)]
probe_5bands("PeakOnly 2-tone (start=0)", x_p, ov_p)

x_v = array('f', [0.0]*(4*N))
for i in range(N): x_v[4*i] = 0.45*math.sin(2*math.pi*521.0*i/fs)
ov_v = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
probe_5bands("VelOnly 521Hz@0.45", x_v, ov_v)
