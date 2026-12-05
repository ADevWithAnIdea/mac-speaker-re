import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages import stage10b_lsm_pdef as s10b

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0; N = 4096
ov_p = [("LSM",1048580,1.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0),("LSM",1048590,0.0)]

# Measure EXACT g[0..4] at k=240 of b2, b3, b4, b5 on (1.8*cos450 + 0.2*cos900, start=512)
# Use +/- 1e-4 orthogonal probes at 150, 450, 600, 900, 6000 Hz!
x0 = array('f', [0.0]*(4*N))
for i in range(512, N):
    x0[4*i] = 1.8*math.cos(2*math.pi*450.0*(i-512)/fs) + 0.2*math.cos(2*math.pi*900.0*(i-512)/fs)

def get_5band_gains(run_fn, blks=[2, 3, 4, 5, 6]):
    y0 = run_fn(x0)
    out = {}
    for b_idx, freq in enumerate([150.0, 450.0, 600.0, 900.0, 6000.0]):
        xc = array('f', x0); xs = array('f', x0)
        for i in range(N):
            w = 2*math.pi*freq*i/fs
            xc[4*i] += 1e-4*math.cos(w); xs[4*i] += 1e-4*math.sin(w)
        yc = run_fn(xc); ys = run_fn(xs)
        out[b_idx] = []
        for blk in blks:
            # average over k=200..255 so any tiny derivative cancels? No, k=240 is fine if signal is clean,
            # wait: for 450 & 900 Hz the probe perturbs the peak slightly, so use 1e-5!
            t = blk*256 + 240
            w = 2*math.pi*freq*(t - 352)/fs
            g = ((yc[t]-y0[t])*math.cos(w) + (ys[t]-y0[t])*math.sin(w)) / 1e-4
            out[b_idx].append(g)
    return out

# Actually better: use a PURE 1-sample step or two tones that DON'T collide with probes?
# Wait: for B0 (150), B2 (600), B4 (6000) there is ZERO collision! For B1 (450) and B3 (900),
# just demodulate the ACTUAL 450 Hz and 900 Hz signal directly over 320 samples? No, 1 block is 256 samples.
# With amp=1e-5, perturbation is 1e-5, totally linear!
def get_5band_gains_clean(run_fn, blks=[2, 3, 4, 5]):
    y0 = run_fn(x0)
    out = {}
    for b_idx, freq in enumerate([150.0, 450.0, 600.0, 900.0, 6000.0]):
        eps = 1e-5
        xcp = array('f', x0); xcm = array('f', x0)
        xsp = array('f', x0); xsm = array('f', x0)
        for i in range(N):
            w = 2*math.pi*freq*i/fs
            xcp[4*i] += eps*math.cos(w); xcm[4*i] -= eps*math.cos(w)
            xsp[4*i] += eps*math.sin(w); xsm[4*i] -= eps*math.sin(w)
        ycp = run_fn(xcp); ycm = run_fn(xcm)
        ysp = run_fn(xsp); ysm = run_fn(xsm)
        out[b_idx] = []
        for blk in blks:
            # average over k=200..248
            acc = 0.0
            for k in range(200, 248):
                t = blk*256 + k
                w = 2*math.pi*freq*(t - 352)/fs
                dc = (ycp[t]-ycm[t])/(2*eps)
                ds = (ysp[t]-ysm[t])/(2*eps)
                acc += dc*math.cos(w) + ds*math.sin(w)
            out[b_idx].append(acc/48.0)
    return out

or_g = get_5band_gains_clean(lambda x: oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_p)[0::4])
pr_g = get_5band_gains_clean(lambda x: s10b.Stage10bLSMPdef.from_lsm_params(params, overrides=ov_p).process_interleaved(x, block_size=256)[0::4])

print("=== PeakOnly (1.8*cos450 + 0.2*cos900, start=512): per-band gains (OR / PR) ===")
for b_idx in range(5):
    row = [f"b{blk}:{or_g[b_idx][j]:.5f}/{pr_g[b_idx][j]:.5f}" for j, blk in enumerate([2, 3, 4, 5])]
    print(f"  B{b_idx}: " + "  ".join(row))
