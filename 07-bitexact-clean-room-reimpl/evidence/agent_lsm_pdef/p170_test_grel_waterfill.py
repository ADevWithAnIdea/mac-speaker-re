"""Probe 170: Test g_rel-initialized water-filling (starting each chunk from released gain g_rel[b])!"""
import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0; BS = 256; N = 4096; pb = 1034 * 1024
ov_v0 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
ov_00 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]

# Check EXACT block-by-block g0 and g2 of Oracle on 150@0.60 + 600@0.02 (IgnLo=1, def vs noRel) AND 150@0.40 + 600@0.02 (IgnLo=0)!
def proj_blk(arr, f, b):
    sc=ss=0.0; w=2*math.pi*f/fs; base=b*BS
    # Use last 160 samples (after ramp!) - wait: 150Hz period is 320 samples, so use 320 samples? Or 256 samples with exact ratio!
    # Since 600Hz has period 80 samples, 160 samples = 2.000 exact cycles of 600Hz!
    for k in range(96, 256):
        t = base + k; sc += arr[t]*math.cos(w*t); ss += arr[t]*math.sin(w*t)
    return math.hypot(sc, ss)

print("=== 1. Block-by-block g2(b) on 150@0.60 + 600@0.02 (IgnLo=1, def vs noRel)! ===")
x = array.array("f", [0.0]*(4*N))
for i in range(512, N): x[4*i+0] = 0.60*math.sin(2*math.pi*150*(i-512)/fs) + 0.02*math.sin(2*math.pi*600*(i-512)/fs)
y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_00)[0::4]
y_def = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v0)[0::4]
y_nr  = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                       overrides=ov_v0+[("LSM",1048577,10000.0),("LSM",1048594,10000.0)])[0::4]
for b in range(2, 15):
    u6 = proj_blk(y0, 600, b)
    if u6 > 1e-6:
        print(f"  b={b:2d}: g2_def={proj_blk(y_def,600,b)/u6:.5f}  g2_noRel={proj_blk(y_nr,600,b)/u6:.5f}")

print("\n=== 2. Check sample-by-sample v_0 + g2*v_2 peak & worst_i for 150@0.60 + 600@0.02! ===")
# Build exact H_v(z) biquad (same as stage10b) and check v_0[t] and v_2[t]
mb = 12288
rdc=params[mb+1]["val"]; bl=params[mb+4]["val"]; mms=params[mb+5]["val"]*1e-3
rms=params[mb+6]["val"]; kms=params[mb+7]["val"]; vfs=params[pb]["val"]; vlim=params[pb+9]["val"]
def make_hv():
    k = 2.0 * fs
    a0 = rdc * (mms*k*k + rms*k + kms) + bl*bl*k
    b0 = bl*k / a0; b1 = 0.0; b2 = -bl*k / a0
    a1 = (rdc * (2*kms - 2*mms*k*k)) / a0
    a2 = (rdc * (mms*k*k - rms*k + kms) - bl*bl*k) / a0
    return b0, b1, b2, a1, a2
b0,b1,b2,a1,a2 = make_hv()
def run_hv(sig):
    z1=z2=0.0; out=[]
    for u in sig:
        v = u * vfs
        y = b0*v + z1; z1 = b1*v - a1*y + z2; z2 = b2*v - a2*y
        out.append(y)
    return out
u0 = [0.60*math.sin(2*math.pi*150*i/fs) for i in range(1024)]
u2 = [0.02*math.sin(2*math.pi*600*i/fs) for i in range(1024)]
v0 = run_hv(u0)[512:]; v2 = run_hv(u2)[512:]
for g2_try in [1.0, 0.543, 0.40, 0.2818]:
    best = 0.0; bi = 0
    for i in range(len(v0)):
        s = abs(v0[i] + g2_try * v2[i])
        if s > best: best = s; bi = i
    sgn = 1.0 if (v0[bi] + g2_try*v2[bi]) >= 0 else -1.0
    print(f"  g2={g2_try:.4f}: max|v|={best:.5f} at i={bi:3d}: sgn*v0={sgn*v0[bi]:+.5f}, sgn*g2*v2={sgn*g2_try*v2[bi]:+.5f} (sgn*v2={sgn*v2[bi]:+.5f})")

print("\n=== 3. WAIT A SECOND! Check g2_def vs g2_noRel on 200Hz@0.65 & 350Hz@0.50 & 521Hz@0.45 & 1000Hz@0.55! ===")
for freq, amp in [(200.0, 0.65), (350.0, 0.50), (521.0, 0.45), (1000.0, 0.55)]:
    x = array.array("f", [0.0]*(4*N))
    for i in range(512, N): x[4*i+0] = amp * math.sin(2*math.pi*freq*(i-512)/fs)
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_00)[0::4]
    y_def = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v0)[0::4]
    y_nr  = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                           overrides=ov_v0+[("LSM",1048577,10000.0),("LSM",1048594,10000.0)])[0::4]
    def sg(y):
        n=d=0.0
        for i in range(2560, 3840): u=y0[i]; n+=y[i]*u; d+=u*u
        return n/d
    print(f"  f={freq:6.1f}Hz: g_def={sg(y_def):.6f}  g_noRel={sg(y_nr):.6f}  diff={sg(y_def)-sg(y_nr):+.6f}")
