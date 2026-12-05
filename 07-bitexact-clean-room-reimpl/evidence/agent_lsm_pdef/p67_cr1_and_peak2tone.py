import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0

print("=== 1. VelOnly 521+600 Hz (CompRes=1): WHY 28.18 dB vs 46.41 dB (CR=0)?! ===")
N8 = 8192
xv = array.array("f", [0.0] * (N8 * 4))
for i in range(N8):
    env = min(1.0, i / 500.0)
    xv[i * 4] = env * (0.20 * math.sin(2.0 * math.pi * 521.0 * i / fs)
                       + 0.10 * math.sin(2.0 * math.pi * 600.0 * i / fs))
ov_cr1 = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
          ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 1.0)]
ref_cr1 = oracle.run_box("LSM", xv, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_cr1)
poff_cr1 = oracle.run_box("LSM", xv, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=ov_cr1)
pred_cr1 = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_cr1).process_interleaved(xv, 4, 512)

def amp_f(buf, f, s, e):
    n = e - s
    re = sum(buf[i*4] * math.cos(2*math.pi*f*i/fs) for i in range(s, e)) * 2 / n
    im = sum(buf[i*4] * math.sin(2*math.pi*f*i/fs) for i in range(s, e)) * 2 / n
    return math.hypot(re, im), math.atan2(im, re)

for blk in (2, 3, 4, 5, 6, 8, 12, 20, 28):
    s, e = blk * 256, (blk + 1) * 256
    a521_po, _ = amp_f(poff_cr1, 521.0, s, e)
    a521_or, _ = amp_f(ref_cr1, 521.0, s, e)
    a521_pr, _ = amp_f(pred_cr1, 521.0, s, e)
    a600_po, _ = amp_f(poff_cr1, 600.0, s, e)
    a600_or, _ = amp_f(ref_cr1, 600.0, s, e)
    a600_pr, _ = amp_f(pred_cr1, 600.0, s, e)
    me = max(abs(ref_cr1[i*4] - pred_cr1[i*4]) for i in range(s, e))
    print(f"  blk {blk:2d}: 521Hz g_or={a521_or/a521_po:.5f} g_pr={a521_pr/a521_po:.5f} | 600Hz g_or={a600_or/a600_po:.5f} g_pr={a600_pr/a600_po:.5f} | max_err={me:.6f}")

print("\n=== 1b. Test SINGLE sine (150, 300, 450, 521, 600, 900 Hz) with CR=0 vs CR=1 (MaxVelAtten=40, IgnoreLow=0)! ===")
ov_v_cr0 = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
            ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
            ("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0)]
ov_v_cr1 = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
            ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 1.0),
            ("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0)]
for f_hz in (150.0, 300.0, 450.0, 521.0, 600.0, 900.0):
    xs = array.array("f", [0.0] * (N8 * 4))
    for i in range(N8):
        xs[i*4] = 0.25 * min(1.0, i/1000.0) * math.sin(2.0 * math.pi * f_hz * i / fs)
    r0 = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v_cr0)
    r1 = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v_cr1)
    p1_poff = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=ov_v_cr1)
    pr1 = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_v_cr1).process_interleaved(xs, 4, 512)
    a0, _ = amp_f(r0, f_hz, 4096, 7680)
    a1, _ = amp_f(r1, f_hz, 4096, 7680)
    ap1, _ = amp_f(p1_poff, f_hz, 4096, 7680)
    apr1, _ = amp_f(pr1, f_hz, 4096, 7680)
    # Check: if CompRes runs BEFORE protection, steady output amplitude a1 MUST equal a0!
    # Wait: if CompRes runs AFTER protection, a1 would equal a0 * (ap1 / 0.25)!
    print(f"  f={f_hz:5.0f} Hz: H_comp={ap1/0.25:.5f} | a_out(CR=0)={a0:.6f} | a_out(CR=1)={a1:.6f} | pred(CR=1)={apr1:.6f} | a1/a0={a1/a0:.5f}")

print("\n=== 1c. Test PeakOnly single impulse (2.0) with CR=1 vs CR=0 (does CompRes run BEFORE or AFTER PeakOnly?!) ===")
xi = array.array("f", [0.0] * (4096 * 4))
xi[2048 * 4] = 2.0
ov_pk_cr1 = [("LSM", 1048580, 1.0), ("LSM", 1048590, 0.0), ("LSM", 1048581, 0.0),
             ("LSM", 1048582, 0.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 1.0)]
r_pk1 = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk_cr1)
p_pk1 = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk_cr1).process_interleaved(xi, 4, 512)
res_pk1 = oracle.compare_f32(r_pk1, p_pk1)
print(oracle.fmt_cmp("PeakOnly imp=2.0 (CR=1)", res_pk1))

print("\n=== 2. PeakOnly TWO NON-OVERLAPPING PULSES in SAME 256-chunk (n=2050 & n=2150)! ===")
# Put a 1.5 peak in Band 1 (450 Hz 64-sample burst) at n=2048..2112 AND a 1.3 peak in Band 4 (12 kHz impulse) at n=2140!
#Wait: easier! Put imp1=2.0 at n=2050 (fb_ctr=2210, chunk 8) AND imp2=1.5 at n=2080 (fb_ctr=2240, chunk 8)!
# Even better: Band 1 burst (450 Hz) peaked at 1.4 inside chunk 8 + Band 4 impulse (2.0) at 2080 inside chunk 8!
ov_pk0 = [("LSM", 1048580, 1.0), ("LSM", 1048590, 0.0), ("LSM", 1048581, 0.0),
          ("LSM", 1048582, 0.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0)]
x2p = array.array("f", [0.0] * (4096 * 4))
# Band 1 Hann-windowed 450 Hz burst centered at n=2000 (fb_ctr=2160, chunk 8 [2048..2303]!), peak 1.4!
for k in range(-64, 65):
    w = 0.5 * (1.0 + math.cos(math.pi * k / 64.0))
    x2p[(2000 + k) * 4] += 1.4 * w * math.cos(2.0 * math.pi * 450.0 * k / fs)
# Band 4 impulse of 2.0 at n=2100 (fb_ctr=2260, STILL chunk 8 [2048..2303]!)
x2p[2100 * 4] += 2.0
r_2p = oracle.run_box("LSM", x2p, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk0)
p_2p = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk0).process_interleaved(x2p, 4, 512)
print(f"  At Band-1 burst peak (i={2000+352}): in=1.400, oracle={r_2p[(2000+352)*4]:.6f}, pred={p_2p[(2000+352)*4]:.6f}")
print(f"  At Band-4 imp peak   (i={2100+352}): in=2.000, oracle={r_2p[(2100+352)*4]:.6f}, pred={p_2p[(2100+352)*4]:.6f}")
print(oracle.fmt_cmp("PeakOnly two disjoint peaks in same chunk", oracle.compare_f32(r_2p, p_2p)))
