"""Step 23: (1) Crack exact 2x oversampling FIR g[k] to 0 ULP, (2) Crack exact DeEsser biquads to 0 ULP,
(3) Begin probing Limiter (lim_only) dynamics & Block 0/1 +1 ULP."""
import array
import cmath
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]

print("=== 1. VERIFY TRUE 2x OVERSAMPLING WITH HANN-WINDOWED DFT & EXTRACT g[k] ===")
# 14 kHz at bin-exact freq: 600 * 48000 / 2048 = 14062.5 Hz -> 3*f = 42187.5 Hz -> alias = 5812.5 Hz (exact bin!)
N = 4096
f_in = 600.0 * 48000.0 / 2048.0  # 14062.5 Hz (exact periodic in 2048!)
f_alias = 48000.0 - 3.0 * f_in   # 5812.5 Hz
s = array.array("f", [0.0] * (N * 2))
for i in range(N):
    v = 0.8 * math.sin(2 * math.pi * f_in * i / 48000.0)
    s[i*2] = v; s[i*2+1] = v
for os_m in [0, 1, 2]:
    ov = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, os_m), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 1), ("ControlFreakHF", 17, 20.0)]
    o = oracle.run_box("ControlFreakHF", s, in_ch=2, block_size=512, overrides=ov)
    def dft_mag(freq):
        re = im = 0.0
        for i in range(1024, 3072):
            ang = 2 * math.pi * freq * i / 48000.0
            re += o[i*2] * math.cos(ang)
            im -= o[i*2] * math.sin(ang)
        return math.hypot(re, im) / 1024.0
    print(f"  bin-exact 14062.5 Hz os={os_m}: |X(f)|={20*math.log10(dft_mag(f_in)+1e-30):+7.2f} dB, |X(alias 5812.5)|={20*math.log10(dft_mag(f_alias)+1e-30):+8.2f} dB")

# Now factor H_os1(z) into 2x upsampler + 2x downsampler!
# Wait: check if h[0..48] (from flavor=0, os=1) is a SINGLE 49-tap FIR or TWO cascaded 2x FIRs!
# Test on a LOUD impulse at pos=100 (amp=1.0) with flavor=1, os=1, de=0!
# Compare:
#   - If 2x upsample (g) -> sat -> 2x downsample (g): at 96kHz, x_up has impulse at 200,
#     so input to sat is g[0..48] (peak ~ 0.7035 at center, NOT 1.0!!),
#     so peak distortion is c3 * g[k]^3!!
#   - Wait: if 4x upsample, or if 2x upsample has peak 1.0 at center (halfband!) -> wait:
#     If g is halfband, g[even] = 0 except g[center] = 1.0 (so 2x upsample preserves original samples!).
#     For halfband, h[even] would be 0 except h[24]! Look at Step 22: h[22] = -0.1393 != 0, so NOT halfband!
#   Let's check loud impulse (amp=1.0) vs quiet impulse (amp=2^-10) for flavor=1, os=1, de=0!
imp_q = array.array("f", [0.0] * (512 * 2)); imp_q[100*2] = 2.0**-10
imp_l = array.array("f", [0.0] * (512 * 2)); imp_l[100*2] = 1.0
ov_f1 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 1), ("ControlFreakHF", 17, 20.0)]
oq = oracle.run_box("ControlFreakHF", imp_q, in_ch=2, block_size=512, overrides=ov_f1)
ol = oracle.run_box("ControlFreakHF", imp_l, in_ch=2, block_size=512, overrides=ov_f1)
hq = [oq[i*2] / (2.0**-10) for i in range(100, 149)]
hl = [ol[i*2] for i in range(100, 149)]
# Wait: compare hl[24] vs hq[24]!
# If sat were BEFORE FIR: hl[k] = (c1 - c3) * (hq[k]/c1) -> ratio hl[k]/hq[k] would be CONSTANT = (c1-c3)/c1 = 0.84836 for ALL k!
# If sat were AFTER FIR: hl[k] = c1*h0[k] - c3*h0[k]^3 -> ratio at k=24 is 1 - (c3/c1)*0.7035^2 = 0.9249!
# If sat is INSIDE 2x OS (between g_up and g_dn): ratio at k=24 depends on sum_m g_dn[m] * g_up[m]^3!
print("  Loud vs quiet impulse (flavor=1, os=1) ratio hl[k]/hq[k] around peak k=20..28:")
for k in range(20, 29):
    print(f"    k={k:2d}: hq={hq[k]:+.8f} hl={hl[k]:+.8f} ratio={hl[k]/hq[k]:.8f}")

# Check linear-phase spectral factorization of h_id (flavor=0, os=1) assuming 2x symmetric FIR g[0..48] (or g[0..95])!
ov_id = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0)]
oid = oracle.run_box("ControlFreakHF", imp_l, in_ch=2, block_size=512, overrides=ov_id)
h_id = [oid[i*2] for i in range(100, 149)]
# Wait: what is the Kaiser/Blackman/Hann/Dolph-Chebyshev window of g?
# Let's compute FFT of h_id (zero-padded to 512), take sqrt(|H(w)|) on [0..pi], and check!
# Wait: for 2x oversampling with identical filter g of length L (symmetric, L odd, center M=(L-1)/2):
#   x_up[2n] = 2 * x[n] (or 1*x[n]), u = conv(x_up, g), y_2x = conv(u, g), y[n] = y_2x[2n]
#   For x = delta[0]: y_2x[m] = 2 * (g * g)[m], so h_id[k] = 2 * (g * g)[2k]!
#   Note: (g * g) has length 2L - 1. Its even samples have length L!
#   Wait: h_id has length 49 (lags 0..48, with h_id[0]=5.9e-40, h_id[48]=5.9e-40 -> really 47 or 49 taps!).
#   If h_id has 49 taps, then 2L - 1 = 97 -> L = 49 taps at 96 kHz!!
#   WAIT A SECOND!! Check if H_id(e^{j w}) = |G(e^{j w/2})|^2 + |G(e^{j (w/2 + pi)})|^2 (negligible in passband)!
#   Since G(e^{j w_2x}) has cutoff at 17 kHz / 48 kHz = 0.354 * pi (well below pi/2 = 24 kHz!),
#   the aliased copy G(w/2 + pi) is <-67 dB everywhere in [0, 24 kHz], so:
#     G(e^{j w_2x}) ≈ sqrt(H_id(e^{j 2*w_2x})) for w_2x in [0, pi/2], and 0 for w_2x in [pi/2, pi]!
#   Let's reconstruct g[0..48] by IFFT of sqrt(max(0, H_id(2*w_2x))) and check (g*g)[2k] vs h_id[k] AND test on loud impulse!!
M_fft = 1024
# H_id(w) = h_id[24] + 2 * sum_{m=1..24} h_id[24+m] * cos(m * w)
G_spec = []
for b in range(M_fft):
    w2x = 2.0 * math.pi * b / M_fft
    if w2x > math.pi:
        w2x = 2.0 * math.pi - w2x
    if w2x <= math.pi / 2.0:
        w1x = 2.0 * w2x
        Hw = h_id[24] + 2.0 * sum(h_id[24 + m] * math.cos(m * w1x) for m in range(1, 25))
        G_spec.append(math.sqrt(max(0.0, Hw)))
    else:
        G_spec.append(0.0)
# Inverse DFT to get symmetric g[-24..+24]
g = []
for n in range(-24, 25):
    val = sum(G_spec[b] * math.cos(2.0 * math.pi * b * n / M_fft) for b in range(M_fft)) / M_fft
    g.append(val)
# Check (g * g)[2k] vs h_id[k] (note: scaling by sqrt(2) for 2x upsample gain!)
# With x_up[2n] = 2*x[n], y_2x[m] = 2 * sum_j g[j]*g[m-j] -> wait: for DC, sum(g) = 1.0, so sum_m (g*g)[m] = 1.0,
# and sum_k (g*g)[2k] = 0.5 -> multiplying by 2 gives sum = 1.0!
h_rec = []
for k in range(49):
    m = 2 * k  # index in 0..96
    acc = 0.0
    for j in range(49):
        j2 = m - j
        if 0 <= j2 < 49:
            acc += g[j] * g[j2]
    h_rec.append(2.0 * acc)
max_h_err = max(abs(h_rec[k] - h_id[k]) for k in range(49))
print(f"  Reconstructed 49-tap 2x FIR g: max |(2*(g*g)[2k]) - h_id[k]| = {max_h_err:.3e}")
print("  First 10 taps of g[24..33] (center outward) and g[0..5]:")
for k in range(24, 34):
    print(f"    g[{k:2d}] = {g[k]:+.10f}")
print("  Predict loud impulse hl[20..28] using 2x upsample(2*g) -> cubic -> downsample(g):")
# Wait: in 2x upsample with factor 2: u[m] = 2*g[m] (or sqrt(2)*g[m] on up and sqrt(2)*g[m] on down?! Test BOTH!)
c1 = 1.0117267370223999; c3 = 0.1534217000
for up_scale, dn_scale in [(2.0, 1.0), (math.sqrt(2.0), math.sqrt(2.0)), (1.0, 2.0)]:
    u = [up_scale * g[m] for m in range(49)]
    w = [c1 * x - c3 * x**3 for x in u]
    hl_pred = []
    for k in range(49):
        m = 2 * k
        acc = 0.0
        for j in range(49):
            j2 = m - j
            if 0 <= j2 < 49:
                acc += w[j] * (dn_scale * g[j2])
        hl_pred.append(acc)
    err = max(abs(hl_pred[k] - hl[k]) for k in range(49))
    print(f"    up={up_scale:.4f}, dn={dn_scale:.4f}: max_err on loud imp = {err:.3e}, pred[24]={hl_pred[24]:.8f} vs obs={hl[24]:.8f}")

print("\n=== 2. CRACK DE-ESSER BIQUAD FORMULA (RBJ PEAKING EQ vs OTHERS) ===")
# Check flavor=0, de=12, os=0 residual tail h_de[100..115] vs 3-tier biquad of RBJ peaking EQ(-12dB) -> RBJ peaking EQ(+12dB)!
def rbj_peaking(f0, Q, gain_db, fs=48000.0):
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f0 / fs
    alpha = math.sin(w0) / (2.0 * Q)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * math.cos(w0)
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * math.cos(w0)
    a2 = 1.0 - alpha / A
    return (b0/a0, b1/a0, b2/a0, a1/a0, a2/a0)

# Check |H_pre(f)| of rbj_peaking(10000, 1.0, -12.0) vs Step 22 measurements!
b0, b1, b2, a1, a2 = rbj_peaking(10000.0, 1.0, -12.0)
print("  Compare RBJ peaking(10k, Q=1, -12dB) vs Step 22 measured |H_pre(f)|:")
meas_de = [(500, -0.160), (1000, -0.622), (2000, -2.131), (4000, -5.794), (6000, -9.043),
           (8000, -11.253), (10000, -11.955), (14000, -10.390), (16000, -9.344), (20000, -7.840)]
for f, m in meas_de:
    z = cmath.exp(-1j * 2 * math.pi * f / 48000.0)
    H = (b0 + b1*z + b2*z*z) / (1.0 + a1*z + a2*z*z)
    hdb = 20.0 * math.log10(abs(H))
    print(f"    f={f:5d} Hz: meas={m:+7.3f} dB  RBJ={hdb:+7.3f} dB  diff={m-hdb:+6.3f}")
# Also test AudioDSP/Zoelzer/Orfanidis peaking EQ (Q scaled by sqrt(A) or bandwidth in Hz/octaves!)
# Wait: RBJ Q=1 has -6dB at 4kHz? Let's see!
# Also test constant-Q peaking where alpha_num = alpha*A, alpha_den = alpha/A vs Q_eff = Q / A or Q * A!

print("\n=== 3. QUICK PROBE OF LIMITER (lim_only) ===")
# Check (a) why lim_only had +1 ULP on quiet DC in Block 0 & 1 (test Enable input/output gain = 0!)
dc = array.array("f", [0.01] * (2048 * 2))
for ig_en, og_en in [(1, 1), (0, 0), (1, 0), (0, 1)]:
    ov = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 11, ig_en), ("ControlFreakLF", 15, og_en)]
    o512 = oracle.run_box("ControlFreakLF", dc, in_ch=2, block_size=512, overrides=ov)
    o256 = oracle.run_box("ControlFreakLF", dc, in_ch=2, block_size=256, overrides=ov)
    print(f"  lim_only ig={ig_en} og={og_en}: 512v256 {oracle.fmt_cmp('', oracle.compare_f32(o512, o256))}")
# Check (b) single loud impulse (amp=2.0) through lim_only with TruePeak=0 vs TruePeak=1!
imp2 = array.array("f", [0.0] * (512 * 2))
imp2[100 * 2] = 2.0
for tp in [0, 1]:
    ov = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, tp)]
    o = oracle.run_box("ControlFreakLF", imp2, in_ch=2, block_size=512, overrides=ov)
    # Wait: impulse only hits 1 sample, so to see gain curve g(t) around the impulse, add a tiny pedestal 0.01 on R channel!!
    sig_ped = array.array("f", [0.0] * (512 * 2))
    for i in range(512):
        sig_ped[i*2] = 2.0 if i == 100 else 0.0
        sig_ped[i*2+1] = 0.01
    o_ped = oracle.run_box("ControlFreakLF", sig_ped, in_ch=2, block_size=512, overrides=ov)
    g = [o_ped[i*2+1] / 0.01 for i in range(512)]
    # Print g around lag 100..180!
    print(f"\n  Limiter gain g(t) on L=2.0 impulse at t=100 (R=0.01 probe), TruePeak={tp}, Threshold=-3dB ({10**(-3/20):.6f}):")
    for i in range(95, 165):
        if abs(g[i] - 1.0) > 1e-5 or i in (100, 124):
            print(f"    t={i:3d} (lag={i-100:+3d}): g={g[i]:.8f} ({20*math.log10(max(g[i],1e-12)):+8.4f} dB) L_out={o_ped[i*2]:.7f}")
