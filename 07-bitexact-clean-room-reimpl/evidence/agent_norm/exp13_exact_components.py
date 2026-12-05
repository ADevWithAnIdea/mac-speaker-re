import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

# === 1. Exact resolution & offset of Comp steady state (0.1 dB sweep -6.0..-5.0 dBFS, 4s) ===
print("=== 1. Fine 0.1 dB sweep of Comp steady state (1 kHz L-only, hp=0, 4s = 380 blocks) ===")
n_4s = 512 * 380
for k in range(11):
    amp_db = -6.0 + 0.1 * k
    amp = 10.0 ** (amp_db / 20.0)
    x = array.array("f", [0.0]) * (2 * n_4s)
    for i in range(n_4s):
        x[2*i] = amp * math.sin(2.0 * math.pi * 1000.0 * i / SR)
        x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512, overrides=[("Norm", 10, 0.0)])
    g = y[2*(n_4s-1)+1] / dc
    gdb = 20.0 * math.log10(g)
    # In linear region L in [-6, 0] -> wait at amp_db=-6, L ~ -10.3 which is IN THE KNEE around -12!
    # So use amp_db = +0.0..+1.0 (or target=-20) so we're strictly in linear slope -1/6!
    print(f"  amp={amp_db:+5.1f}: gdb={gdb:+10.6f} dB")

print("\n=== 1b. Fine 0.1 dB sweep in STRICTLY LINEAR region (amp=+0.0..+1.0 dBFS, L in [-4.3..-3.3]) ===")
for k in range(11):
    amp_db = 0.0 + 0.1 * k
    amp = 10.0 ** (amp_db / 20.0)
    x = array.array("f", [0.0]) * (2 * n_4s)
    for i in range(n_4s):
        x[2*i] = amp * math.sin(2.0 * math.pi * 1000.0 * i / SR)
        x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512, overrides=[("Norm", 10, 0.0)])
    g = y[2*(n_4s-1)+1] / dc
    gdb = 20.0 * math.log10(g)
    L_lin = -12.0 - 6.0 * gdb
    print(f"  amp={amp_db:+5.1f}: gdb={gdb:+10.6f} dB -> L={L_lin:+10.6f} (L - amp = {L_lin - amp_db:+10.6f})")

# === 2. Exact steady-state sidechain filter response (4s sine, L in linear region [-5..-1]) ===
print("\n=== 2. Exact steady-state sidechain frequency response (4s, linear region) ===")
# Using amp=1.0 (L-only) at every freq, measure L_lin = -12 - 6*gdb directly!
# To stay strictly above L=-6 (where slope is exact -1/6), use amp=4.0 (+12 dBFS) for low freqs!
b1_bs = [1.53512485958697, -2.69169618940638, 1.19839281085285]
a1_bs = [1.0, -1.69065929318241, 0.73248077421585]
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
    return [norm, -2.0*norm, norm], [1.0, 2.0*(k*k - 1.0)*norm, (1.0 - math.sqrt(2.0)*k + k*k)*norm]

b_hp80, a_hp80 = butter2_hp(80.0)
# Set target=-24, dnRange=12 -> slope above -24 is -(24-12)/24 = -0.5 for L >= -18!
# Even better: target=-30, dnRange=0 -> slope above -30 is -1.0 for L >= -24! (Wait: let's check!)
ov_base_hp0 = [("Norm", 2, -30.0), ("Norm", 5, 0.0), ("Norm", 28, -30.0), ("Norm", 10, 0.0)]
ov_base_st  = [("Norm", 2, -30.0), ("Norm", 5, 0.0), ("Norm", 28, -30.0), ("Norm", 10, 1.0)]
# Wait: with target=-30, dnRange=0, check L = -10 gives gdb = -20! Verify quickly on 1kHz:
for f in [30, 50, 80, 100, 160, 250, 500, 1000, 2000, 4000, 8000, 16000, 20000]:
    amp = 4.0 if f < 100 else 1.0
    amp_db = 20.0 * math.log10(amp)
    x = array.array("f", [0.0]) * (2 * n_4s)
    for i in range(n_4s):
        x[2*i] = amp * math.sin(2.0 * math.pi * f * i / SR)
        x[2*i+1] = dc
    y0 = oracle.run_box("Norm", x, block_size=512, overrides=[("Norm", 10, 0.0)])
    ys = oracle.run_box("Norm", x, block_size=512)
    # Wait: use target=-20, dnRange=0? No, for amp=4.0 at 30 Hz, stock is -13.5 dB -> L ~ -4.3+12-13.5 = -5.8 (right at knee!). Use amp=8.0 for f<100!
    if f < 100:
        amp = 8.0
        amp_db = 20.0 * math.log10(amp)
        for i in range(n_4s): x[2*i] = amp * math.sin(2.0 * math.pi * f * i / SR)
        y0 = oracle.run_box("Norm", x, block_size=512, overrides=[("Norm", 10, 0.0)])
        ys = oracle.run_box("Norm", x, block_size=512)
    g0 = 20.0 * math.log10(y0[2*(n_4s-1)+1] / dc)
    gs = 20.0 * math.log10(ys[2*(n_4s-1)+1] / dc)
    L0 = -12.0 - 6.0 * g0 - amp_db
    Ls = -12.0 - 6.0 * gs - amp_db
    bs_full = biquad_mag_db(b1_bs, a1_bs, f) + biquad_mag_db(b2_bs, a2_bs, f)
    s1_b2 = biquad_mag_db(b1_bs, a1_bs, f) + biquad_mag_db(b_hp80, a_hp80, f)
    print(f"  f={f:5d}: L0={L0:+9.5f} (L0-BS1770={L0-bs_full:+9.5f}) | Ls={Ls:+9.5f} (Ls-(s1+B2)={Ls-s1_b2:+9.5f}) | Ls-L0={Ls-L0:+9.5f}")

# === 3. Exact gate threshold of Detector 3 ===
print("\n=== 3. Exact gate threshold of Detector 3 (4s @ 0 dBFS, then 4s @ X dBFS) ===")
n_8s = 512 * 750
for x_db in [-30, -34, -36, -38, -40, -42, -44, -46, -48, -50]:
    a2 = 10.0 ** (x_db / 20.0)
    x = array.array("f", [0.0]) * (2 * n_8s)
    for i in range(n_8s):
        a = 1.0 if i < 375 * 512 else a2
        x[2*i] = a * math.sin(2.0 * math.pi * 1000.0 * i / SR)
        x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512)
    L_mid = -12.0 - 6.0 * (20.0 * math.log10(y[2*(374*512+511)+1] / dc))
    L_end = -12.0 - 6.0 * (20.0 * math.log10(y[2*(749*512+511)+1] / dc))
    print(f"  0 -> {x_db:+3d} dBFS: dL = {L_end - L_mid:+9.5f}")
