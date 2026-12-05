import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0

print("=== 1. PeakOnly single impulse (2.0 at n=2048) microscope ===")
ov_pk = [
    ("LSM", 1048580, 1.0), ("LSM", 1048590, 0.0), ("LSM", 1048581, 0.0),
    ("LSM", 1048582, 0.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0),
    ("LSM", 1048587, 0.0),
]
Nq = 4096
xp = array.array("f", [0.0] * (Nq * 4))
xp[2048 * 4] = 2.0
ref_p = oracle.run_box("LSM", xp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
pred_p = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk).process_interleaved(xp, 4, 512)
diff_idx = [i for i in range(Nq) if ref_p[i*4] != pred_p[i*4]]
print(f"Diff count={len(diff_idx)}, range=[{min(diff_idx)}..{max(diff_idx)}] (impulse out at {2048+352})")
peak_i = 2048 + 352
eff_amp = 1.0 - 10.0**(-36.0/20.0)
print(f"Peak sample {peak_i}: ref={ref_p[peak_i*4]:.10f}, pred={pred_p[peak_i*4]:.10f}, eff_amp={eff_amp:.10f}, ref/eff_amp={ref_p[peak_i*4]/eff_amp:.10f}")
# Print top 10 largest diffs
errs = sorted(((abs(ref_p[i*4]-pred_p[i*4]), i) for i in diff_idx), reverse=True)
for e, i in errs[:12]:
    print(f"  i={i:4d} (dt={i-peak_i:+4d}): ref={ref_p[i*4]:+.9f}, pred={pred_p[i*4]:+.9f}, diff={ref_p[i*4]-pred_p[i*4]:+.9f}")

# Probe exact PeakOnly gain for impulse amplitudes 1.2, 1.5, 2.0, 4.0, 10.0!
print("\n=== 1b. PeakOnly impulse amplitude sweep (is 0.99 factor constant or band-dependent?) ===")
for amp in (1.05, 1.2, 1.5, 2.0, 4.0, 10.0):
    xa = array.array("f", [0.0] * (Nq * 4))
    xa[2048 * 4] = amp
    r = oracle.run_box("LSM", xa, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    ypk = r[peak_i * 4]
    print(f"  amp={amp:5.2f}: y_peak={ypk:.9f}, y_peak/eff_amp={ypk/eff_amp:.9f}, y_peak/amp={ypk/amp:.9f}")

# Probe exact PeakOnly attack ramp & hold & release using tiny DC probe + impulse at 2048!
print("\n=== 1c. PeakOnly exact gain envelope g(n) on impulse@2048 + tiny DC probe (0.001) ===")
# Wait: better yet, place impulse at different positions inside a 256-sample chunk (2048+0, 2048+64, 2048+128, 2048+192, 2048+255)!
for off in (0, 32, 64, 128, 192, 255):
    xa = array.array("f", [0.0] * (Nq * 4))
    for i in range(Nq):
        xa[i*4] = 0.001  # tiny DC in Band 0
    xa[(2048 + off) * 4] += 2.0
    r = oracle.run_box("LSM", xa, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    # Find first sample where r != 0.001 (ignoring impulse +/-160 ringing) and check exact attack start!
    # Wait: use 3000 Hz probe (Band 4, which has 0.65 of impulse?!) or check impulse center gain
    # Even cleaner: find first sample where r[i*4] != 0.001 before impulse ringing starts (2048+off+352 - 160 = 2240+off)
    # Wait: impulse ringing starts at 2048+off+352-159 = 2241+off! Let's check BEFORE 2241+off!
    start_atk = -1
    for i in range(1500, 2240 + off):
        if abs(r[i*4] - 0.001) > 1e-7:
            start_atk = i
            break
    print(f"  imp_pos={2048+off:4d} (off={off:3d}): imp_out={2048+off+352:4d}, first_gain_change={start_atk:4d} (imp_out - start = {2048+off+352 - start_atk if start_atk>0 else -1})")

print("\n=== 2. VelOnly saturated 521 Hz steady-state [4096..7680] microscope ===")
ov_vel0 = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
]
N8 = 8192
xvs = array.array("f", [0.0] * (N8 * 4))
for i in range(N8):
    xvs[i*4] = 0.45 * math.sin(2.0 * math.pi * 521.0 * i / fs)
ref_vs = oracle.run_box("LSM", xvs, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel0)
pred_vs = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_vel0).process_interleaved(xvs, 4, 512)
# Measure exact complex gain (amp & phase) in [4096..7680]
def cplx_amp(buf, f, s, e):
    n = e - s
    re = sum(buf[i*4] * math.cos(2*math.pi*f*i/fs) for i in range(s, e)) * 2 / n
    im = sum(buf[i*4] * math.sin(2*math.pi*f*i/fs) for i in range(s, e)) * 2 / n
    return math.hypot(re, im), math.atan2(im, re)

a_ref, p_ref = cplx_amp(ref_vs, 521.0, 4096, 7680)
a_prd, p_prd = cplx_amp(pred_vs, 521.0, 4096, 7680)
print(f"  521Hz@0.45 steady: ref_amp={a_ref:.8f} (g={a_ref/0.45:.8f}), pred_amp={a_prd:.8f} (g={a_prd/0.45:.8f}), ratio={a_ref/a_prd:.8f}, dphase={p_ref-p_prd:+.8f} rad")
# Check if ParasiticResistance (1058817) affects VelOnly!
for rpar in (0.0, 0.246, 1.0, 5.0):
    r = oracle.run_box("LSM", xvs, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off",
                       overrides=ov_vel0 + [("LSM", 1058817, rpar)])
    a, _ = cplx_amp(r, 521.0, 4096, 7680)
    print(f"  ParasiticResistance={rpar:5.3f}: amp={a:.8f} (g={a/0.45:.8f})")

# Check unsaturated 521 Hz AND 150, 300, 450, 600, 750, 900 Hz @ 0.15 with MaxVelocityAttenuation=30 dB!
print("\n=== 3. VelOnly single-sine exact gain vs frequency (MaxVelAtten=30 dB, IgnoreLow=0, IgnoreHigh=0) ===")
ov_vel_clean = ov_vel0 + [("LSM", 1058838, 30.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0)]
for f_hz in (150.0, 300.0, 450.0, 521.0, 600.0, 750.0, 900.0, 1200.0, 1950.0):
    xt = array.array("f", [0.0] * (N8 * 4))
    for i in range(N8):
        env = min(1.0, i / 500.0)
        xt[i*4] = 0.50 * env * math.sin(2.0 * math.pi * f_hz * i / fs)
    r_or = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel_clean)
    r_pr = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_vel_clean).process_interleaved(xt, 4, 512)
    ao, _ = cplx_amp(r_or, f_hz, 4096, 7680)
    ap, _ = cplx_amp(r_pr, f_hz, 4096, 7680)
    # Also check peak-to-peak modulation of gain across chunks!
    c_gains = []
    for blk in range(16, 30):
        s, e = blk*256, (blk+1)*256
        ac, _ = cplx_amp(r_or, f_hz, s, e)
        c_gains.append(ac / 0.50)
    print(f"  f={f_hz:6.1f} Hz: g_or={ao/0.50:.7f} (range {min(c_gains):.6f}..{max(c_gains):.6f}), g_pr={ap/0.50:.7f}, ratio_or/pr={ao/ap:.7f}")
