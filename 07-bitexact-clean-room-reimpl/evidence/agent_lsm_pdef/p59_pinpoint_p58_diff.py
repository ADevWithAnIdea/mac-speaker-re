import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from p58_test_new_peak_and_vel import sim_ch0, H_band, vb0, vb2, va1, va2, vfs0, vlim0, waterfill

fs = 48000.0
ov_pk = [("LSM", 1048580, 1.0), ("LSM", 1048590, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0)]
ov_v0 = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0)]
ov_v_all = ov_v0 + [("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0)]

print("=== 1. PeakOnly 2-tone (450 + 900 Hz): compare oracle vs p58 chunk-by-chunk ===")
N8 = 8192
u2 = [min(1.0, i/500.0) * (0.9*math.sin(2*math.pi*450*i/fs) + 0.7*math.sin(2*math.pi*900*i/fs)) for i in range(N8)]
xp2 = array.array("f", [0.0]*(N8*4))
for i in range(N8): xp2[i*4] = u2[i]
ref_p2 = oracle.run_box("LSM", xp2, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
ref_p2_c0 = array.array("f", [ref_p2[i*4] for i in range(N8)])
pr_p2 = sim_ch0(u2, mode="peak", atk_margin=0.99)
# Print 450 Hz and 900 Hz amplitudes per chunk for oracle vs pred!
for blk in (2, 3, 4, 5, 6, 8, 12, 20, 28):
    s, e = blk*256, (blk+1)*256
    def amp_f(buf, f):
        re = sum(buf[i]*math.cos(2*math.pi*f*i/fs) for i in range(s, e))*2/256
        im = sum(buf[i]*math.sin(2*math.pi*f*i/fs) for i in range(s, e))*2/256
        return math.hypot(re, im)
    print(f"  blk {blk:2d}: 450Hz or={amp_f(ref_p2_c0,450):.5f} pr={amp_f(pr_p2,450):.5f} | 900Hz or={amp_f(ref_p2_c0,900):.5f} pr={amp_f(pr_p2,900):.5f} | max_err={max(abs(ref_p2_c0[i]-pr_p2[i]) for i in range(s,e)):.5f}")

print("\n=== 2. VelOnly imp=1.0: inspect exact peak & ringing residual! ===")
ui = [0.0]*4096; ui[2048] = 1.0
xi = array.array("f", [0.0]*(4096*4)); xi[2048*4] = 1.0
ref_vi = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v_all)
ref_vi_c0 = array.array("f", [ref_vi[i*4] for i in range(4096)])
pr_vi = sim_ch0(ui, mode="vel", use_zero_init_hv=True, use_soft_knee=True, atk_margin=0.99, vel_max_db=40.0, ign_lo=False, ign_hi=False)
print(f"  imp=1.0 peak i=2400: or={ref_vi_c0[2400]:.8f}, pr={pr_vi[2400]:.8f}")
# Print the 5 band gains of oracle on imp=1.0 by projecting y_or - y_unlim onto H_band!
# Wait: check exact v_ir[n] per band for imp=1.0!
u_band = [[0.0]*4096 for _ in range(5)]
for b in range(5):
    for lag in range(-159, 160):
        u_band[b][2048 + 160 - lag] = H_band[b][lag + 159]
v_band = [[0.0]*4096 for _ in range(5)]
for b in range(5):
    z1 = z2 = 0.0
    for n in range(2048-160, 2304):
        vv = u_band[b][n] * vfs0
        y = vb0*vv + z1; z1 = -va1*y + z2; z2 = vb2*vv - va2*y
        v_band[b][n] = y
# Find peak of sum(v_band[b][n]) in [2048..2303]
best_n = max(range(2048, 2304), key=lambda n: abs(sum(v_band[b][n] for b in range(5))))
s_best = sum(v_band[b][best_n] for b in range(5))
print(f"  Peak of v_band sum at n={best_n} (2048+160={2208}): sum={s_best:.8f}, per-band={[round(v_band[b][best_n],6) for b in range(5)]}")
# Wait: what is y_or at lags -5..+5?
for lag in (-5, -2, -1, 0, 1, 2, 5):
    i = 2400 + lag
    print(f"  lag={lag:+2d} (i={i}): or={ref_vi_c0[i]:+.8f}, pr={pr_vi[i]:+.8f}, diff={ref_vi_c0[i]-pr_vi[i]:+.8f}")

print("\n=== 3. VelOnly 4000Hz: where is the remaining error (onset vs steady-state)? ===")
uf = [min(1.0, i/1000.0)*0.80*math.sin(2*math.pi*4000*i/fs) for i in range(N8)]
xf = array.array("f", [0.0]*(N8*4))
for i in range(N8): xf[i*4] = uf[i]
rf = oracle.run_box("LSM", xf, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v_all)
rf_c0 = array.array("f", [rf[i*4] for i in range(N8)])
pf = sim_ch0(uf, mode="vel", use_zero_init_hv=True, use_soft_knee=True, atk_margin=0.99, vel_max_db=40.0, ign_lo=False, ign_hi=False)
for blk in range(0, 32, 2):
    s, e = blk*256, (blk+1)*256
    ro = math.sqrt(sum(rf_c0[i]**2 for i in range(s, e))/256)
    rp = math.sqrt(sum(pf[i]**2 for i in range(s, e))/256)
    me = max(abs(rf_c0[i]-pf[i]) for i in range(s, e))
    print(f"  blk {blk:2d}: rms_or={ro:.6f}, rms_pr={rp:.6f}, ratio={ro/rp if rp>1e-9 else 1:.6f}, max_err={me:.6f}")
