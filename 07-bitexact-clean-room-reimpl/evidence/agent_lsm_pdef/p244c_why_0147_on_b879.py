import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024
ps = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(ps)
cfg0 = st0.cfg_c.ch[0]
rdc, bl, mms, rms, kms = cfg0.rdc_ohms, cfg0.bl_tm, cfg0.mms_grams*1e-3, cfg0.rms_kg_s, cfg0.kms_n_m
g0_ts = bl/(rdc*mms); d1 = (rms+bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*SR; a0_c = K*K+d1*K+w0_sq
bv0 = g0_ts*K/a0_c; a1_c = 2.0*(w0_sq-K*K)/a0_c; a2_c = (K*K-d1*K+w0_sq)/a0_c
vlim = cfg0.velocity_limit[0]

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

p = oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32"
raw = array.array("f"); raw.frombytes(p.read_bytes())
chs = oracle.deinterleave(raw, 4)
b0, b1 = 860, 895; Nc = (b1-b0)*256; zc = array.array("f", [0.0]*Nc)
inpc = oracle.interleave([chs[0][b0*256:b1*256], zc, zc, zc])
ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
       ("LSM",P0+22,30.0),("LSM",P0+23,0.0),("LSM",P0+24,0.0)]
yu = oracle.deinterleave(oracle.run_box("LSM", inpc, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]
yo = oracle.deinterleave(oracle.run_box("LSM", inpc, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
for _, pid, val in ovs:
    if pid in ps: ps[pid]["val"] = val
st = Stage10bLSMPdef.from_lsm_params(ps)
yg = oracle.deinterleave(st.process_interleaved(inpc, 4, block_size=256), 4)[0]

vu = run_hv(yu); vo = run_hv(yo); vg = run_hv(yg)
print(f"v_lim = {vlim:.5f}")
for bi in range(15, 25):
    i0, i1 = bi*256, (bi+1)*256
    pu = max(abs(vu[k]) for k in range(i0,i1))
    po = max(abs(vo[k]) for k in range(i0,i1))
    pg = max(abs(vg[k]) for k in range(i0,i1))
    ru = math.sqrt(sum(yu[k]**2 for k in range(i0,i1))/256)
    ro = math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/256)
    rg = math.sqrt(sum(yg[k]**2 for k in range(i0,i1))/256)
    print(f"  b={b0+bi}: v_unlim={pu/vlim:5.2f}x (1/v={vlim/max(pu,1e-9):.3f}) | v_or={po/vlim:4.2f}x (g_or={ro/ru:.3f}) | v_got={pg/vlim:4.2f}x (g_got={rg/ru:.3f})")
