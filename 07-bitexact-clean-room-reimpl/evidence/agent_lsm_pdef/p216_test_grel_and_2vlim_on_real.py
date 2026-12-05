import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034 * 1024
params = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(params)
cfg = st0.cfg_c.ch[0]
v_lim = cfg.velocity_limit[0]; vfs = cfg.volts_full_scale

# 1. Inspect VelOnly 521Hz@0.45 (exact probe11 test!) block-by-block!
print("=== 1. VelOnly 521Hz@0.45 (exact probe11 test) block-by-block: Oracle vs Ours ===")
N = 8192
x = [0.45 * math.sin(2.0 * math.pi * 521.0 * i / SR) for i in range(N)]
z = array.array("f", [0.0]*N)
inp = oracle.interleave([array.array("f", x), z, z, z])
ovs_off = [("LSM", 1048587, 0.0)]
ovs_on = [
    ("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
    ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
]
yu = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="off", block_size=256, overrides=ovs_off), 4)[0]
yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs_on), 4)[0]
p_mod = {k: dict(v) for k, v in params.items()}
for _, pid, val in ovs_on:
    if pid in p_mod: p_mod[pid]["val"] = val
st = Stage10bLSMPdef.from_lsm_params(p_mod)
ym = oracle.deinterleave(st.process_interleaved(inp, in_ch=4, block_size=256), 4)[0]

for blk in range(0, 32):
    i0 = blk * 256; i1 = i0 + 256
    ru = math.sqrt(sum(yu[k]**2 for k in range(i0, i1)) / 256)
    ro = math.sqrt(sum(yo[k]**2 for k in range(i0, i1)) / 256)
    rm = math.sqrt(sum(ym[k]**2 for k in range(i0, i1)) / 256)
    err = max(abs(yo[k] - ym[k]) for k in range(i0, i1))
    go = ro / ru if ru > 1e-6 else 1.0
    gm = rm / ru if ru > 1e-6 else 1.0
    if blk < 12 or blk % 4 == 0:
        print(f"  blk={blk:2d}: g_oracle={go:.6f}  g_ours={gm:.6f}  diff={gm-go:+.6f}  max_abs={err:.3e}")

# 2. Check 521 Hz at amp=0.08 (UNSATURATED! MaxAtt=11 dB NOT hit!) vs amp=0.45 (SATURATED at MaxAtt=11 dB!)
print("\n=== 2. VelOnly 521 Hz across amps (0.04, 0.08, 0.12, 0.20, 0.45) with CR=0 ===")
for amp in (0.04, 0.08, 0.12, 0.20, 0.30, 0.45):
    x2 = [amp * math.sin(2.0 * math.pi * 521.0 * i / SR) for i in range(N)]
    inp2 = oracle.interleave([array.array("f", x2), z, z, z])
    yu2 = oracle.deinterleave(oracle.run_box("LSM", inp2, in_ch=4, protection="off", block_size=256, overrides=ovs_off), 4)[0]
    yo2 = oracle.deinterleave(oracle.run_box("LSM", inp2, in_ch=4, protection="default", block_size=256, overrides=ovs_on), 4)[0]
    st2 = Stage10bLSMPdef.from_lsm_params(p_mod)
    ym2 = oracle.deinterleave(st2.process_interleaved(inp2, in_ch=4, block_size=256), 4)[0]
    sig_p = sum(yo2[k]**2 for k in range(4096, 7680))
    err_p = sum((yo2[k] - ym2[k])**2 for k in range(4096, 7680))
    snr_st = 10*math.log10(sig_p / max(err_p, 1e-30))
    sig_all = sum(yo2[k]**2 for k in range(N))
    err_all = sum((yo2[k] - ym2[k])**2 for k in range(N))
    snr_all = 10*math.log10(sig_all / max(err_all, 1e-30))
    go_st = math.sqrt(sum(yo2[k]**2 for k in range(4096, 7680)) / sum(yu2[k]**2 for k in range(4096, 7680)))
    gm_st = math.sqrt(sum(ym2[k]**2 for k in range(4096, 7680)) / sum(yu2[k]**2 for k in range(4096, 7680)))
    print(f"  amp={amp:4.2f}: g_oracle={go_st:.6f}  g_ours={gm_st:.6f}  SNR_full={snr_all:6.2f} dB  SNR_steady={snr_st:6.2f} dB")

# 3. Check 521Hz@0.45 with MaxAtt=11 dB vs MaxAtt=30 dB!
print("\n=== 3. VelOnly 521Hz@0.45 with MaxAtt=30 dB vs MaxAtt=11 dB (CR=0) ===")
for ma in (11.0, 30.0):
    ovs_m = ovs_on + [("LSM", P0 + 22, ma)]
    yo2 = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs_m), 4)[0]
    p_m = {k: dict(v) for k, v in p_mod.items()}; p_m[P0 + 22]["val"] = ma
    st2 = Stage10bLSMPdef.from_lsm_params(p_m)
    ym2 = oracle.deinterleave(st2.process_interleaved(inp, in_ch=4, block_size=256), 4)[0]
    snr_all = 10*math.log10(sum(yo2[k]**2 for k in range(N)) / max(sum((yo2[k]-ym2[k])**2 for k in range(N)), 1e-30))
    snr_st = 10*math.log10(sum(yo2[k]**2 for k in range(4096, 7680)) / max(sum((yo2[k]-ym2[k])**2 for k in range(4096, 7680)), 1e-30))
    go_st = math.sqrt(sum(yo2[k]**2 for k in range(4096, 7680)) / sum(yu[k]**2 for k in range(4096, 7680)))
    gm_st = math.sqrt(sum(ym2[k]**2 for k in range(4096, 7680)) / sum(yu[k]**2 for k in range(4096, 7680)))
    print(f"  MaxAtt={ma:4.1f} dB: g_oracle={go_st:.6f}  g_ours={gm_st:.6f}  SNR_full={snr_all:6.2f} dB  SNR_steady={snr_st:6.2f} dB")
