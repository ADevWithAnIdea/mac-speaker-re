import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
params = oracle.get_box_params("AID37_general", "LSM")

def cmp_blocks(label, x0, ovs, n_blks=16):
    N = len(x0)
    z = array.array("f", [0.0]*N)
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="off", block_size=256, overrides=[o for o in ovs if o[1]==1048587]), 4)[0]
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ovs)
    yp = oracle.deinterleave(st.process_interleaved(inp, 4, 256), 4)[0]
    res = oracle.compare_f32(yo, yp)
    print(f"\n=== {label}: SNR={res['snr_db']:.2f} dB, max_abs={res['max_abs']:.5f} ===")
    for b in range(min(n_blks, N//256)):
        s0 = b * 256
        err = max(abs(yo[i]-yp[i]) for i in range(s0, s0+256))
        ru = math.sqrt(sum(yu[i]**2 for i in range(s0, s0+256))/256)
        ro = math.sqrt(sum(yo[i]**2 for i in range(s0, s0+256))/256)
        rp = math.sqrt(sum(yp[i]**2 for i in range(s0, s0+256))/256)
        if err > 1e-5 or b < 6:
            print(f"  b{b:2d}: max_err={err:.6f}  gO={ro/(ru+1e-12):.5f}  gP={rp/(ru+1e-12):.5f}")

# 1. PeakOnly 2-tone (450+900Hz, start=0)
N = 8192
x_pk = [0.6*math.sin(2*math.pi*450.0*n/SR) + 0.6*math.sin(2*math.pi*900.0*n/SR) for n in range(N)]
cmp_blocks("PeakOnly 2-tone (450+900Hz start=0)", x_pk,
           [("LSM", 1048587, 0.0), ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)], 12)

# 2. DispOnly 80Hz@0.8 (lim=0.20mm)
N2 = 16384
x_dp = [0.8*math.sin(2*math.pi*80.0*n/SR) for n in range(N2)]
cmp_blocks("DispOnly 80Hz@0.8 (lim=0.20mm)", x_dp,
           [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 1.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1034*1024+2, 0.0002)], 16)

# 3. VelOnly 521Hz@0.45 (CR=0)
x_v = [0.45*math.sin(2*math.pi*521.0*n/SR) for n in range(N)]
cmp_blocks("VelOnly 521Hz@0.45 (CR=0)", x_v,
           [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0)], 16)
