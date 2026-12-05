import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
cap_path = oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32"
x = oracle.read_f32(cap_path)
chs = oracle.deinterleave(x, 4)
# Take first 40 blocks (10240 samples)
N = 40 * 256
z = array.array("f", [0.0] * N)
x_sub = oracle.interleave([chs[0][:N], chs[1][:N], z, z])
ovs = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0)]
ref = oracle.deinterleave(oracle.run_box("LSM", x_sub, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ovs), 4)
unlim = oracle.deinterleave(oracle.run_box("LSM", x_sub, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off"), 4)
st = Stage10bLSMPdef.from_lsm_params(params, overrides=ovs)
pred = oracle.deinterleave(st.process_interleaved(x_sub, in_ch=4, block_size=256), 4)

# Compute 5-band DFT energy on b=16..28 for ch0!
def dft_peaks(sig, s0, length=256):
    # Return top 3 frequencies (bin * 187.5 Hz)
    bins = []
    for k in range(1, length//2):
        re = sum(sig[s0+n]*math.cos(2*math.pi*k*n/length) for n in range(length))
        im = sum(sig[s0+n]*math.sin(2*math.pi*k*n/length) for n in range(length))
        bins.append((math.hypot(re, im)*2/length, k*48000.0/length))
    bins.sort(reverse=True)
    return [(round(f, 0), round(a, 4)) for a, f in bins[:3]]

print("=== system_sounds_v100 ch0 (ch2/3=0) blocks 14..28 ===")
for b in range(14, 29):
    s0 = b * 256
    ru = math.sqrt(sum(unlim[0][i]**2 for i in range(s0, s0+256))/256)
    rr = math.sqrt(sum(ref[0][i]**2 for i in range(s0, s0+256))/256)
    rp = math.sqrt(sum(pred[0][i]**2 for i in range(s0, s0+256))/256)
    err = math.sqrt(sum((ref[0][i]-pred[0][i])**2 for i in range(s0, s0+256))/256)
    # Check ratio at top 2 freqs of unlim!
    pks = dft_peaks(unlim[0], s0)
    f_ratios = []
    for f, a in pks[:2]:
        if a > 0.01:
            k = int(round(f * 256 / 48000.0))
            def mag(sig):
                re = sum(sig[s0+n]*math.cos(2*math.pi*k*n/256) for n in range(256))
                im = sum(sig[s0+n]*math.sin(2*math.pi*k*n/256) for n in range(256))
                return math.hypot(re, im)
            mu = mag(unlim[0]) + 1e-12
            f_ratios.append(f"{int(f)}Hz:O={mag(ref[0])/mu:.3f}/P={mag(pred[0])/mu:.3f}")
    print(f"b={b:2d}: u={ru:.4f} gO={rr/(ru+1e-9):.4f} gP={rp/(ru+1e-9):.4f} err={err:.5f} | {'  '.join(f_ratios)}")

print("\n=== Check if ch0 MaxVelAtten or IgnLo/IgnHi or CR explains b=22 ===")
for label, extra in [
    ("default", []),
    ("FRel=20ms", [("LSM", 1048577, 20.0)]),
    ("FRel=10000ms", [("LSM", 1048577, 10000.0)]),
    ("IgnLo=0", [("LSM", 1034*1024+23, 0.0)]),
    ("IgnHi=0", [("LSM", 1034*1024+24, 0.0)]),
    ("MaxAtt=30", [("LSM", 1034*1024+22, 30.0)]),
]:
    r_t = oracle.deinterleave(oracle.run_box("LSM", x_sub, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ovs+extra), 4)[0]
    st_t = Stage10bLSMPdef.from_lsm_params(params, overrides=ovs+extra)
    p_t = oracle.deinterleave(st_t.process_interleaved(x_sub, in_ch=4, block_size=256), 4)[0]
    s0 = 22 * 256
    ru = math.sqrt(sum(unlim[0][i]**2 for i in range(s0, s0+256))/256)
    rr = math.sqrt(sum(r_t[i]**2 for i in range(s0, s0+256))/256)
    rp = math.sqrt(sum(p_t[i]**2 for i in range(s0, s0+256))/256)
    res = oracle.compare_f32(r_t, p_t)
    print(f"  {label:14s}: b22 gO={rr/ru:.4f} gP={rp/ru:.4f} | 40-blk SNR={res['snr_db']:6.2f} dB")
