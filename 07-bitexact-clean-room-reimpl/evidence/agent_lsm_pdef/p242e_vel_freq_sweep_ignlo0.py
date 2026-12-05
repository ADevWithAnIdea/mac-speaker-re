import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P1 = 1035*1024
ps = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(ps)
cfg0 = st0.cfg_c.ch[0]

def snr_db(ref, got):
    return 10*math.log10(sum(r*r for r in ref)/max(sum((r-g)**2 for r,g in zip(ref,got)), 1e-30))

# Exact steady-state |H_v(jw)| for our current TS model
rdc, bl, mms, rms, kms = cfg0.rdc_ohms, cfg0.bl_tm, cfg0.mms_grams*1e-3, cfg0.rms_kg_s, cfg0.kms_n_m
g0_ts = bl/(rdc*mms); d1 = (rms+bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*SR; a0_c = K*K+d1*K+w0_sq
bv0 = g0_ts*K/a0_c; a1_c = 2.0*(w0_sq-K*K)/a0_c; a2_c = (K*K-d1*K+w0_sq)/a0_c
def hv_our(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0/z
    return abs((bv0 - bv0*zm1*zm1)/(1.0 + a1_c*zm1 + a2_c*zm1*zm1)) * cfg0.volts_full_scale

print("=== 1. FREQUENCY SWEEP OF VelOnly (CR=0, IgnLo=0, IgnHi=0, MaxAtt=30, FastRel=1, LowRel=1) ===")
print(f"  ch0 v_lim = {cfg0.velocity_limit[0]:.6f}")
N = 16384; z = [0.0]*N
ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
       ("LSM",1048577,1.0),("LSM",1048594,1.0),
       ("LSM",P0+22,30.0),("LSM",P0+23,0.0),("LSM",P0+24,0.0)]
ps_ov = oracle.get_box_params("AID37_general", "LSM")
for _, pid, val in ovs:
    if pid in ps_ov: ps_ov[pid]["val"] = val

for f in [60, 80, 100, 120, 160, 200, 250, 300, 400, 521, 600, 750, 900, 1200, 1500, 2000, 3000]:
    # Target velocity = 3.0 * v_lim so steady g ≈ 0.33 (well inside linear regime!)
    hv = hv_our(f)
    amp = min(0.8, 3.0 * cfg0.velocity_limit[0] / max(hv, 1e-6))
    x0 = [amp * math.sin(2*math.pi*f*n/SR) for n in range(N)]
    inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", z), array.array("f", z)])
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    st = Stage10bLSMPdef.from_lsm_params(ps_ov)
    yg = oracle.deinterleave(st.process_interleaved(inp, 4, block_size=256), 4)[0]
    i0, i1 = 20*256, 56*256
    g_or = math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/sum(yu[k]**2 for k in range(i0,i1)))
    g_gt = math.sqrt(sum(yg[k]**2 for k in range(i0,i1))/sum(yu[k]**2 for k in range(i0,i1)))
    s_st = snr_db(yo[i0:i1], yg[i0:i1])
    # Implied Oracle |Hv(f)| from steady gain (v_lim / (g_or * amp / 0.99))
    hv_or = cfg0.velocity_limit[0] / max(g_or * amp / 0.99, 1e-9)
    print(f"  f={f:4d} Hz: g_or={g_or:.4f}, g_got={g_gt:.4f} (ratio={g_gt/g_or:.4f}) | steady SNR={s_st:6.2f} dB | Hv_or/Hv_our={hv_or/hv:.4f}")

print("\n=== 2. INSPECT WORST BLOCKS OF system_sounds_v100 WITH CR=0, IgnLo=0, MaxAtt=30 ===")
p = oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32"
raw = array.array("f"); raw.frombytes(p.read_bytes())
chs = oracle.deinterleave(raw, 4)
Nc = len(chs[0]); zc = array.array("f", [0.0]*Nc)
inp_c = oracle.interleave([chs[0], chs[1], zc, zc])
ovs_c = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
         ("LSM",P0+22,30.0),("LSM",P1+22,30.0),("LSM",P0+23,0.0),("LSM",P1+23,0.0)]
yu_c = oracle.deinterleave(oracle.run_box("LSM", inp_c, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]
yo_c = oracle.deinterleave(oracle.run_box("LSM", inp_c, 4, block_size=256, protection="default", overrides=ovs_c), 4)[0]
ps_c = oracle.get_box_params("AID37_general", "LSM")
for _, pid, val in ovs_c:
    if pid in ps_c: ps_c[pid]["val"] = val
st_c = Stage10bLSMPdef.from_lsm_params(ps_c)
yg_c = oracle.deinterleave(st_c.process_interleaved(inp_c, 4, block_size=256), 4)[0]
errs = sorted([(sum((yo_c[k]-yg_c[k])**2 for k in range(b*256,(b+1)*256)), b) for b in range(Nc//256)], reverse=True)
tot = sum(e for e,_ in errs)
for e, b in errs[:6]:
    i0, i1 = b*256, (b+1)*256
    ru = math.sqrt(sum(yu_c[k]**2 for k in range(i0,i1))/256)
    ro = math.sqrt(sum(yo_c[k]**2 for k in range(i0,i1))/256)
    rg = math.sqrt(sum(yg_c[k]**2 for k in range(i0,i1))/256)
    # dominant freq in block
    best_f = max(range(50, 2500, 50), key=lambda f: math.hypot(sum(yu_c[k]*math.cos(2*math.pi*f*k/SR) for k in range(i0,i1)), sum(yu_c[k]*math.sin(2*math.pi*f*k/SR) for k in range(i0,i1))))
    print(f"  b={b:4d} ({100*e/tot:4.1f}%, dom={best_f:4d}Hz): u={ru:.4f}, or={ro:.4f} (g={ro/ru:.3f}), got={rg:.4f} (g={rg/ru:.3f})")
