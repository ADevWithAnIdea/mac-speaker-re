import sys, math, random
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0

# First print Ch0..Ch3 Mask* parameter IDs and default values!
print("=== Mask* parameter IDs across Ch0..Ch3 ===")
for ch_idx, base in enumerate([1058816, 1059840, 1060864, 1061888]):
    items = []
    for pid, info in sorted(params.items()):
        if isinstance(info, dict) and base <= pid < base + 1024:
            nm = info.get("name", "")
            if "Mask" in nm or "VelocityLimit" in nm or "Bandwidth" in nm or "SystemNumber" in nm:
                items.append(f"{pid}:{nm}={info.get('val')}")
    print(f"  Ch{ch_idx} (base {base}): " + ", ".join(items))

# Linear E_mask meter on Ch0:
# ME = [0, 45, 90, 120], VL = [0.05, 0.50, 0.95] -> V_lim = 0.05 + 0.01 * E_mask for E_mask in [0, 90] dB!
# Drive ch0 with 521 Hz @ 0.45 -> velocity without limiting is ~2.8 m/s (well above 0.95 m/s),
# so ch0 steady-state amplitude is directly proportional to V_lim!
ov_meter = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0),  # MaxVelocityAttenuation = 40 dB (no floor hit)
    ("LSM", 1058825, 0.05),  # Ch0 VelocityLimit0
    ("LSM", 1058826, 0.50),  # Ch0 VelocityLimit1
    ("LSM", 1058827, 0.95),  # Ch0 VelocityLimit2
    ("LSM", 1058828, 0.0),   # Ch0 MaskEnergy0
    ("LSM", 1058829, 45.0),  # Ch0 MaskEnergy1
    ("LSM", 1058830, 90.0),  # Ch0 MaskEnergy2
    ("LSM", 1058831, 120.0), # Ch0 MaskEnergy3
]

# Calibrate amplitude-to-V_lim ratio with ch2=0 (V_lim=0.05) and ch2=0 with VL0=0.50 (V_lim=0.50)!
N_cal = 16384
x_cal = array('f', [0.0]*(4*N_cal))
for i in range(N_cal):
    x_cal[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)

def amp_521(y0, i0, i1):
    re = im = 0.0
    M = i1 - i0
    for k in range(M):
        i = i0 + k
        w = 0.5*(1.0 - math.cos(2*math.pi*k/M))
        ph = 2*math.pi*521.0*i/fs
        re += w * y0[i] * math.cos(ph)
        im += w * y0[i] * math.sin(ph)
    return 2.0 * math.hypot(re, im) / (0.5 * M)

y_cal0 = oracle.run_box("LSM", x_cal, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_meter)[0::4]
ov_cal50 = ov_meter + [("LSM", 1058825, 0.50)]
y_cal50 = oracle.run_box("LSM", x_cal, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_cal50)[0::4]
a05 = amp_521(y_cal0, 12288, 16384)
a50 = amp_521(y_cal50, 12288, 16384)
amp_per_vl = (a50 - a05) / (0.50 - 0.05)
print(f"\nCalibration: amp(VL=0.05)={a05:.6f}, amp(VL=0.50)={a50:.6f}, ratio={a50/a05:.4f} (expected 10.0), amp_per_vl={amp_per_vl:.6f}")

def measure_emask(ch2_sig, extra_ov=None):
    N = len(ch2_sig)
    x = array('f', [0.0]*(4*N))
    for i in range(N):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        x[4*i + 2] = ch2_sig[i]
    ov = ov_meter + (extra_ov or [])
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    a = amp_521(y0, N - 4096, N)
    vl = a / amp_per_vl
    # E_mask = (vl - 0.05) / 0.01
    return (vl - 0.05) * 100.0, vl

# Pre-generate deterministic white noise
rng = random.Random(12345)
N = 24576  # 512 ms (plenty of settle time for MaskAttack=75ms)
wn_raw = [rng.gauss(0.0, 1.0) for _ in range(N)]
rms_wn = math.sqrt(sum(v*v for v in wn_raw) / N)
wn_0db = [v / rms_wn for v in wn_raw]  # 0 dBFS RMS

def make_tones(freqs, rms_db=-20.0, random_phase=True):
    r = random.Random(42)
    target_rms = 10.0**(rms_db / 20.0)
    # Each sine has RMS = amp / sqrt(2); sum of K orthogonal sines has RMS = sqrt(K) * amp / sqrt(2)
    amp = target_rms * math.sqrt(2.0 / len(freqs))
    phases = [r.uniform(0, 2*math.pi) if random_phase else 0.0 for _ in freqs]
    sig = [0.0]*N
    for f, ph in zip(freqs, phases):
        w = 2*math.pi*f/fs
        for i in range(N):
            sig[i] += amp * math.sin(w*i + ph)
    return sig

print("\n=== EXPERIMENT A: Harmonic / Multi-Tone Stacks on ch2 (fixed total RMS = -20 dBFS) ===")
e_wn, _ = measure_emask([v * 0.1 for v in wn_0db])
print(f"  White noise @ -20 dBFS (ref):                 E_mask = {e_wn:6.2f} dB")

# Single tone sweep @ -20 dBFS
for f in [3500.0, 5000.0, 7500.0, 9500.0]:
    e, _ = measure_emask(make_tones([f], -20.0))
    print(f"  K= 1 tone @ {f:5.0f} Hz (-20 dBFS):              E_mask = {e:6.2f} dB")

# Spread evenly across [3.2 .. 9.8 kHz] (log-spaced and linear-spaced)
for K in [2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32, 64]:
    freqs = [3200.0 + (9800.0 - 3200.0) * (j + 0.5) / K for j in range(K)]
    e, _ = measure_emask(make_tones(freqs, -20.0))
    print(f"  K={K:2d} tones LIN-spread [3.2..9.8k] (-20dBFS):  E_mask = {e:6.2f} dB")

print("\n--- Compare K tones LOG-spread vs PACKED in [5.0..5.6k] vs 2-per-Bark ---")
for K in [4, 7, 8, 14, 16]:
    freqs_log = [3200.0 * (9800.0/3200.0)**((j + 0.5)/K) for j in range(K)]
    e_log, _ = measure_emask(make_tones(freqs_log, -20.0))
    freqs_pk = [5000.0 + 600.0 * (j + 0.5) / K for j in range(K)]
    e_pk, _ = measure_emask(make_tones(freqs_pk, -20.0))
    print(f"  K={K:2d}: LOG-spread = {e_log:6.2f} dB  |  PACKED[5.0..5.6k] = {e_pk:6.2f} dB")

print("\n--- Chime (3.1k, 5.8k, 7.9k @ -15 dBFS) + additive WN floor ---")
chime = make_tones([3100.0, 5800.0, 7900.0], -15.0)
for nf_db in [-80, -60, -50, -40, -30, -20]:
    nf = 10.0**(nf_db / 20.0)
    mix = [c + nf * w for c, w in zip(chime, wn_0db)]
    e_mix, _ = measure_emask(mix)
    e_wn_only, _ = measure_emask([nf * w for w in wn_0db])
    print(f"  Chime(-15) + WN({nf_db:3d} dBFS): E_mask = {e_mix:6.2f} dB  (WN-only = {e_wn_only:6.2f} dB)")

print("\n--- Check MaskBandMin / MaskBandMax (Ch0 vs Ch2!) ---")
# Test changing Ch0 MaskBandMin (1058821) vs Ch2 MaskBandMin (1060869) on 32-tone [3.2..9.8k]!
s32 = make_tones([3200.0 + 6600.0*(j+0.5)/32 for j in range(32)], -20.0)
e_def, _ = measure_emask(s32)
e_ch0, _ = measure_emask(s32, [("LSM", 1058821, 7000.0)])
e_ch2, _ = measure_emask(s32, [("LSM", 1060869, 7000.0)])
print(f"  32-tone default: {e_def:.2f} dB | Ch0 MaskBandMin=7k: {e_ch0:.2f} dB | Ch2 MaskBandMin=7k: {e_ch2:.2f} dB")
