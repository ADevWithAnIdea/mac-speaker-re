import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P1 = 1035*1024
p = oracle.CAPTURES_DIR / "music_synth_v100_Pdef" / "09_ControlFreak.f32"
raw = array.array("f"); raw.frombytes(p.read_bytes())
chs = oracle.deinterleave(raw, 4)

b0, b1 = 720, 755; Nc = (b1-b0)*256; zc = array.array("f", [0.0]*Nc)
inpc = oracle.interleave([chs[0][b0*256:b1*256], zc, zc, zc])
ovs = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0)]
yu = oracle.deinterleave(oracle.run_box("LSM", inpc, 4, block_size=256, protection="off"), 4)[0]
yo = oracle.deinterleave(oracle.run_box("LSM", inpc, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
ps = oracle.get_box_params("AID37_general", "LSM")
for _, pid, val in ovs:
    if pid in ps: ps[pid]["val"] = val
st = Stage10bLSMPdef.from_lsm_params(ps)
yg = oracle.deinterleave(st.process_interleaved(inpc, 4, block_size=256), 4)[0]

cfg0 = st.cfg_c.ch[0]
rdc, bl, mms, rms, kms = cfg0.rdc_ohms, cfg0.bl_tm, cfg0.mms_grams*1e-3, cfg0.rms_kg_s, cfg0.kms_n_m
g0_ts = bl/(rdc*mms); d1 = (rms+bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*SR; a0_c = K*K+d1*K+w0_sq
bv0 = g0_ts*K/a0_c; a1_c = 2.0*(w0_sq-K*K)/a0_c; a2_c = (K*K-d1*K+w0_sq)/a0_c
vlim = cfg0.velocity_limit[0]
def run_hv(sig):
    z1 = z2 = 0.0; out = []
    for s in sig:
        vv = s * cfg0.volts_full_scale
        y = bv0*vv + z1; z1 = -a1_c*y + z2; z2 = -bv0*vv - a2_c*y
        out.append(y)
    return out
vu, vo, vg = run_hv(yu), run_hv(yo), run_hv(yg)

print(f"=== music_synth b=735..747 (CR=1, ch2=0, VelOnly, v_lim={vlim:.5f}) ===")
for bi in range(15, 28):
    i0, i1 = bi*256, (bi+1)*256
    ru = math.sqrt(sum(yu[k]**2 for k in range(i0,i1))/256)
    ro = math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/256)
    rg = math.sqrt(sum(yg[k]**2 for k in range(i0,i1))/256)
    pu = max(abs(vu[k]) for k in range(i0,i1))/vlim
    po = max(abs(vo[k]) for k in range(i0,i1))/vlim
    pg = max(abs(vg[k]) for k in range(i0,i1))/vlim
    print(f"  b={b0+bi}: u={ru:.4f} | v_u={pu:4.2f}x | or={ro:.4f} (g={ro/ru:.3f}, v={po:4.2f}x) | got={rg:.4f} (g={rg/ru:.3f}, v={pg:4.2f}x)")

print("\n=== ALSO CHECK SAME SLICE WITH FastRel=1, LowRel=1 ===")
ovs1 = ovs + [("LSM",1048577,1.0),("LSM",1048594,1.0)]
yo1 = oracle.deinterleave(oracle.run_box("LSM", inpc, 4, block_size=256, protection="default", overrides=ovs1), 4)[0]
for _, pid, val in ovs1:
    if pid in ps: ps[pid]["val"] = val
st1 = Stage10bLSMPdef.from_lsm_params(ps)
yg1 = oracle.deinterleave(st1.process_interleaved(inpc, 4, block_size=256), 4)[0]
for bi in range(20, 26):
    i0, i1 = bi*256, (bi+1)*256
    ru = math.sqrt(sum(yu[k]**2 for k in range(i0,i1))/256)
    ro = math.sqrt(sum(yo1[k]**2 for k in range(i0,i1))/256)
    rg = math.sqrt(sum(yg1[k]**2 for k in range(i0,i1))/256)
    print(f"  b={b0+bi} (FastRel=1): u={ru:.4f} | or={ro:.4f} (g={ro/ru:.3f}) | got={rg:.4f} (g={rg/ru:.3f})")
