import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P1 = 1035*1024
ps = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(ps)
cfg0 = st0.cfg_c.ch[0]
rdc, bl, mms, rms, kms = cfg0.rdc_ohms, cfg0.bl_tm, cfg0.mms_grams*1e-3, cfg0.rms_kg_s, cfg0.kms_n_m
g0_ts = bl/(rdc*mms); d1 = (rms+bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*SR; a0_c = K*K+d1*K+w0_sq
bv0 = g0_ts*K/a0_c; a1_c = 2.0*(w0_sq-K*K)/a0_c; a2_c = (K*K-d1*K+w0_sq)/a0_c

def run_hv(sig):
    z1 = z2 = 0.0; out = []
    vfs = cfg0.volts_full_scale
    for s in sig:
        vv = s * vfs
        y = bv0 * vv + z1
        z1 = -a1_c * y + z2
        z2 = -bv0 * vv - a2_c * y
        out.append(y)
    return out

vlim = cfg0.velocity_limit[0]

print("=== 1. PURE STEADY 600 Hz (amp=0.18, IgnLo=0, MaxAtt=30) vs FastReleaseTime ===")
N = 32 * 256; z = [0.0]*N
x600 = [0.18*math.sin(2*math.pi*600*n/SR) for n in range(N)]
inp = oracle.interleave([array.array("f", x600), array.array("f", z), array.array("f", z), array.array("f", z)])
yu = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]
for frel in [1.0, 20.0, 50.0, 200.0, 1000.0]:
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",P0+22,30.0),("LSM",P0+23,0.0),("LSM",P0+24,0.0),("LSM",1048577,frel)]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    vo = run_hv(yo)
    pts = []
    for b in [2, 3, 5, 10, 15, 25, 30]:
        i0, i1 = b*256, (b+1)*256
        g = math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/max(sum(yu[k]**2 for k in range(i0,i1)), 1e-12))
        vp = max(abs(vo[k]) for k in range(i0,i1)) / vlim
        pts.append(f"b{b}:{g:.3f}({vp:.2f}x)")
    print(f"  FastRel={frel:6.1f}: " + "  ".join(pts))

print("\n=== 2. CHECK 2-TONE HANDOFF (b0..15=600Hz -> b16..31=160+600Hz): MEASURE ACTUAL v_peak / v_lim! ===")
xh = [0.18*math.sin(2*math.pi*600*n/SR) if n < 16*256 else 0.18*math.sin(2*math.pi*160*n/SR)+0.06*math.sin(2*math.pi*600*n/SR) for n in range(N)]
inph = oracle.interleave([array.array("f", xh), array.array("f", z), array.array("f", z), array.array("f", z)])
for frel in [1.0, 200.0, 1000.0]:
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",P0+22,30.0),("LSM",P0+23,0.0),("LSM",P0+24,0.0),("LSM",1048577,frel)]
    yo = oracle.deinterleave(oracle.run_box("LSM", inph, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    vo = run_hv(yo)
    pts = [f"b{b}:{max(abs(vo[k]) for k in range(b*256,(b+1)*256))/vlim:.2f}x" for b in [15, 17, 18, 19, 20, 22, 24, 30]]
    print(f"  FastRel={frel:6.1f} v_peak/v_lim: " + "  ".join(pts))

print("\n=== 3. CHECK system_sounds b=875..884 (IgnLo=0, MaxAtt=30): MEASURE ACTUAL v_peak / v_lim! ===")
p = oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32"
raw = array.array("f"); raw.frombytes(p.read_bytes())
chs = oracle.deinterleave(raw, 4)
b0, b1 = 860, 895; Nc = (b1-b0)*256; zc = array.array("f", [0.0]*Nc)
inpc = oracle.interleave([chs[0][b0*256:b1*256], zc, zc, zc])
for frel in [1.0, 200.0]:
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",P0+22,30.0),("LSM",P0+23,0.0),("LSM",P0+24,0.0),("LSM",1048577,frel),("LSM",1048594,1.0 if frel==1.0 else 100.0)]
    yo = oracle.deinterleave(oracle.run_box("LSM", inpc, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    vo = run_hv(yo)
    pts = [f"b{b0+bi}:{max(abs(vo[k]) for k in range(bi*256,(bi+1)*256))/vlim:.2f}x" for bi in range(15, 25)]
    print(f"  FastRel={frel:5.1f} v_peak/v_lim: " + "  ".join(pts))
