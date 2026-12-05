import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

# === 1. Compare measured w=0,hp=0 and stock against ITU-R BS.1770-4 K-weighting! ===
# Standard BS.1770-4 48 kHz coefficients:
# Stage 1 (pre-filter high shelf):
b1_bs = [1.53512485958697, -2.69169618940638, 1.19839281085285]
a1_bs = [1.0, -1.69065929318241, 0.73248077421585]
# Stage 2 (RLB high-pass):
b2_bs = [1.0, -2.0, 1.0]
a2_bs = [1.0, -1.99004745483398, 0.99007225036621]

def biquad_mag_db(b, a, f, sr=48000.0):
    w = 2.0 * math.pi * f / sr
    nr = b[0] + b[1]*math.cos(w) + b[2]*math.cos(2*w)
    ni = -b[1]*math.sin(w) - b[2]*math.sin(2*w)
    dr = a[0] + a[1]*math.cos(w) + a[2]*math.cos(2*w)
    di = -a[1]*math.sin(w) - a[2]*math.sin(2*w)
    return 10.0 * math.log10((nr*nr + ni*ni) / (dr*dr + di*di))

def butter2_hp(fc, sr=48000.0):
    k = math.tan(math.pi * fc / sr)
    norm = 1.0 / (1.0 + math.sqrt(2.0)*k + k*k)
    b = [norm, -2.0*norm, norm]
    a = [1.0, 2.0*(k*k - 1.0)*norm, (1.0 - math.sqrt(2.0)*k + k*k)*norm]
    return b, a

def rlb_hp_fc(fc, Q=0.5003270373238773, sr=48000.0):
    # BS.1770 stage 2 with arbitrary fc, Q
    k = math.tan(math.pi * fc / sr)
    norm = 1.0 / (1.0 + k/Q + k*k)
    b = [norm, -2.0*norm, norm]
    a = [1.0, 2.0*(k*k - 1.0)*norm, (1.0 - k/Q + k*k)*norm]
    return b, a

measured_w0_hp0 = {
    30: -8.73652, 50: -4.51990, 80: -2.33620, 100: -1.75782,
    160: -1.09150, 250: -0.82407, 500: -0.63551, 1000: 0.0,
    2000: 2.37490, 4000: 3.27444, 6000: 3.33659, 8000: 3.34679,
    12000: 3.35016, 16000: 3.35059, 20000: 3.35066
}
measured_stock = {
    30: -13.52160, 50: -9.29935, 80: -3.64198, 100: -2.13598,
    160: -0.87376, 250: -0.68989, 500: -0.60103, 1000: 0.0,
    2000: 2.36611, 4000: 3.26343, 6000: 3.32516, 8000: 3.33521,
    12000: 3.33846, 16000: 3.33887, 20000: 3.33895
}

print("=== 1. Comparing w=0,hp=0 vs BS.1770-4 K-weighting ===")
ref_bs_1k = biquad_mag_db(b1_bs, a1_bs, 1000) + biquad_mag_db(b2_bs, a2_bs, 1000)
b_hp80, a_hp80 = butter2_hp(80.0)
ref_s1_hp80_1k = biquad_mag_db(b1_bs, a1_bs, 1000) + biquad_mag_db(b_hp80, a_hp80, 1000)
# What about BS1770 stage1 + stage2(RLB) + HP80? No, wait: check stage1 + butter2_hp(80) vs stock!
for f in sorted(measured_w0_hp0.keys()):
    bs_db = biquad_mag_db(b1_bs, a1_bs, f) + biquad_mag_db(b2_bs, a2_bs, f) - ref_bs_1k
    s1_hp80 = biquad_mag_db(b1_bs, a1_bs, f) + biquad_mag_db(b_hp80, a_hp80, f) - ref_s1_hp80_1k
    # Also test BS1770 stage1 + RLB @ 60Hz (Q=0.5)
    print(f"  f={f:5d}: w0hp0={measured_w0_hp0[f]:+9.5f} BS1770={bs_db:+9.5f} err={measured_w0_hp0[f]-bs_db:+.5f} | stock={measured_stock[f]:+9.5f} s1+B2(80)={s1_hp80:+9.5f} err={measured_stock[f]-s1_hp80:+.5f}")

# WAIT! Check what frequency RLB HPF in w0,hp=0 actually has!
# At 30Hz, BS.1770 is -5.3 dB whereas w0hp0 is -8.74 dB!
# Let's check BS1770 stage1 + 1st-order or 2nd-order HPF!
print("\n=== 1b. Residual w0hp0 - BS1770_stage1 (absolute, shifting 20kHz to +4.000 dB) ===")
s1_20k = biquad_mag_db(b1_bs, a1_bs, 20000)
s1_1k = biquad_mag_db(b1_bs, a1_bs, 1000)
print(f"  BS1770 stage1: 1kHz={s1_1k:+.5f} dB, 20kHz={s1_20k:+.5f} dB, diff={s1_20k-s1_1k:+.5f} dB")
for f in [30, 50, 80, 100, 160, 250, 500, 1000, 2000, 4000, 8000, 20000]:
    s1 = biquad_mag_db(b1_bs, a1_bs, f) - s1_1k
    print(f"  f={f:5d}: w0hp0 - s1 = {measured_w0_hp0[f] - s1:+9.5f} dB | stock - s1 = {measured_stock[f] - s1:+9.5f} dB")

# === 2. Check exact static gain curve table + X-ray L_est[k] on constant sines! ===
print("\n=== 2. Check L_est[k] over time for constant 1 kHz sine (bs=512, 2 sec = 187 blocks) ===")
# First build an exact interpolator for f(L) -> gdb using param 28 at 0.25 dB? No, let's check
# if L_steady matches BS.1770 LKFS = -0.691 + 10*log10(P_L + P_R)!
# Run 6 seconds (288000 samples) at several amplitudes of 1 kHz sine on L only!
n_long = 512 * 400 # 204800 samples = 4.267 sec
for amp_db in [-36, -30, -24, -18, -12, -6, 0]:
    amp = 10.0 ** (amp_db / 20.0)
    x = array.array("f", [0.0]) * (2 * n_long)
    for i in range(n_long):
        x[2*i] = amp * math.sin(2.0 * math.pi * 1000.0 * i / SR)
        x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512)
    pts = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 399]
    gs = [20.0 * math.log10(y[2*(k*512 + 511) + 1] / dc) for k in pts]
    print(f"  amp={amp_db:+3d} dBFS: " + " ".join(f"b{k}:{v:+.3f}" for k, v in zip(pts, gs)))
