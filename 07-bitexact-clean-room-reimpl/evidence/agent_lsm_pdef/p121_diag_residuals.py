import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages import stage10b_lsm_pdef as s10b

fs = 48000.0

params = oracle.get_box_params("AID37_general", "LSM")

def diag(name, x4, ov, n_blks=20):
    yo = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    st = s10b.Stage10bLSMPdef.from_lsm_params(params, overrides=ov)
    yp = st.process_interleaved(x4, block_size=256)[0::4]
    print(f"\n=== {name} ===")
    for b in range(min(n_blks, len(yo)//256)):
        sl = slice(b*256, (b+1)*256)
        eo = yo[sl]; ep = yp[sl]
        ma = max(abs(a-c) for a,c in zip(eo, ep))
        # also ratio of rms
        ro = math.sqrt(sum(v*v for v in eo)/256.0)
        rp = math.sqrt(sum(v*v for v in ep)/256.0)
        print(f"  b{b:2d}: max_abs={ma:.3e}  rms_or={ro:.5f}  rms_pr={rp:.5f}  ratio={rp/ro if ro>1e-9 else 1:.6f}")

# 1. DispOnly 80Hz @ 0.8 (lim=0.10mm)
N = 8192
x_d = array('f', [0.0]*(4*N))
for i in range(N): x_d[4*i] = 0.8 * math.sin(2*math.pi*80.0*i/fs)
ov_d = [("LSM",1048580,0.0),("LSM",1048581,1.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0),("LSM",1058818,1e-4)]
diag("DispOnly 80Hz@0.8 lim=0.10mm", x_d, ov_d, 16)

# 2. VelOnly 521Hz @ 0.45 (default params!)
x_v = array('f', [0.0]*(4*N))
for i in range(N): x_v[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
ov_v = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
diag("VelOnly 521Hz@0.45", x_v, ov_v, 20)

# 3. VelOnly 521@0.2 + 600@0.1
x_2t = array('f', [0.0]*(4*N))
for i in range(N): x_2t[4*i] = 0.2*math.sin(2*math.pi*521.0*i/fs) + 0.1*math.sin(2*math.pi*600.0*i/fs)
diag("VelOnly 521+600", x_2t, ov_v, 16)
