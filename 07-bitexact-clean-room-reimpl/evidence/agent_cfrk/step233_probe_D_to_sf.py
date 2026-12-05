"""Clean-room probe of exact D -> sf transfer function in ControlFreakHF (os=0, de=0, lim=0)."""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x: float) -> int:
    return struct.unpack("I", struct.pack("f", x))[0]

def u2f(u: int) -> float:
    return struct.unpack("f", struct.pack("I", u))[0]

# Use ControlFreakHF with lim=0, sat=1, os=0, de=0, MaxSat=+20 dB (so blk_scale == 1.0 always!)
box = "ControlFreakHF"
ov = [(box, 14, 0), (box, 16, 1), (box, 1, 0), (box, 19, 0), (box, 18, 20.0)]

# Wait: verify param 18 is Max saturation!
p = oracle.get_box_params_by_name("AID37_general", box)
print("HF params:", {k: v for k, v in p.items() if "sat" in k.lower() or "max" in k.lower()})

# Feed 4 blocks of silence (so D drops from 0 -> -12.14 -> -23.05 -> -32.86 -> -41.67 dB!)
#Wait: on block 0, D = -12.14; block 1, D = -23.05; block 2, D = -32.86 (IN [-40, -30]!!);
# And if we put a tiny DC or 100 Hz tone on block 0..3 with amplitude A=0.1, rb ≈ 0 so d_blk = -120 dB!
# Even better: feed 100 Hz sine (A=0.2) + 10 kHz sine (A_hi swept!) for 80 blocks so D settles to steady state!
# Wait: on a single run, let's do 3 blocks of pure 20 Hz tone (A=0.2, where 7k HPF kills it to <1e-12 -> d_blk = -120 dB!)
# Let's check exact D after 3 blocks of 20 Hz + 4th block with varying 10 kHz!
# First: just 5 blocks of pure DC=0.2 (HPF kills DC to 0 -> d_blk = -120.0 dB EXACTLY!)
# Wait: does 7k HPF have a transient on block 0 when DC turns on? YES!
# So start with 40 blocks of DC=0.2 (HPF transient decays to 0 -> D = -120.0 dB), OR just use 100 blocks of
# constant ratio (A_low * DC + A_hi * cos(pi/2 * n) [12 kHz!])?
# Wait: 10 kHz sine has constant RMS per 512 samples? 48000/512 = 93.75 Hz -> 106 * 93.75 = 9937.5 Hz is BIN-EXACT!
# Let's test 50 steady-state ratios (each 200 blocks = 102,400 samples? Too big; 120 blocks -> r^120 = 2.6e-6 -> wait:
# after 200 blocks, r^200 = 6.7e-10 -> float32 D converges to EXACT fixed point D = d_blk!!).
# Even smarter: start from D = -120 dB (200 silence blocks), then feed 1 block of DC=0.2 (so x is constant 0.2,
# NO, DC step creates HPF transient!).
# Best of all: feed 1 run of 120 blocks of silence (D = -120.0), NO — feed 250 blocks of
# x[n] = 0.2 + A_hi * sin(2*pi*106*n/512) -> after 200 blocks, HPF transient is 0 AND D is steady-state!
# Wait: 20 ratios * 180 blocks * 512 = 1.84M samples (takes ~0.3s total in 1 call if we wait 150 blocks per step!).

sr = 48000.0
f_hi = 106.0 * sr / 512.0  # 9937.5 Hz (exact period in 512 samples)
f_lo = 1.0 * sr / 512.0    # 93.75 Hz (exact period in 512 samples, 7k Butter4 atten = -150 dB!)

# Build 21 steps from D = -40 dB to D = -30 dB (every 0.5 dB), 160 blocks per step
# Actually, let's check what 1-step decay from D = 0 dB with pure 0.2 DC gives on blocks 2, 3, 4 first!
c1 = u2f(0x3f818043)
c3 = u2f(0x3e1d1a7f)
ONE = u2f(0x3f800008)

def recover_sf(x_arr, y_arr):
    # Given x[i] and y[i] = (c1*u - c3*u^3)/sf where u = x*sf,
    # y/x = c1 - c3 * x^2 * sf^2  => sf = sqrt((c1 - y/x) / (c3 * x^2))
    # Then refine over +-10 ULP to hit 0/512 diffs!
    best_i = max(range(len(x_arr)), key=lambda i: abs(x_arr[i]))
    x0, y0 = x_arr[best_i], y_arr[best_i]
    val = (c1 - y0 / x0) / (c3 * x0 * x0)
    sf_est = math.sqrt(max(val, 1e-12))
    u0 = f2u(sf_est)
    hits = []
    for du in range(-12, 13):
        sf = u2f(u0 + du)
        inv_sf = struct.unpack("f", struct.pack("f", 1.0 / sf))[0]
        ok = True
        for i in range(0, len(x_arr), 4):
            u = struct.unpack("f", struct.pack("f", x_arr[i] * sf))[0]
            # vDSP_vpoly(-c3, 0, c1, 0): u*(c1 - c3*u*u) or fma
            # Check within 1 ULP for speed, then exact
            w = u * (c1 - c3 * u * u)
            out = struct.unpack("f", struct.pack("f", w * inv_sf))[0]
            if abs(f2u(out) - f2u(y_arr[i])) > 1:
                ok = False
                break
        if ok:
            hits.append(u0 + du)
    return sf_est, hits

# Test 1: 120 blocks of silence -> D = -120.0 (exact!), then 15 blocks of bin-exact 9937.5 Hz sine (A=0.5)
# Wait: on pure 9937.5 Hz sine, rb / rf ≈ 1.0 -> d_blk ≈ 0 dB! So D rises from -120 -> 0 passing through [-40, -30] in ~4 blocks!
# Better: set ratio = 10^(-35/20) so D settles right at -35 dB, or sweep 25 steady-state ratios in [-40, -30]!
n_steps = 25
blk_per_step = 180
total_frames = n_steps * blk_per_step * 512
buf = array.array("f", [0.0]) * (total_frames * 2)
ratios_db = [-40.0 + 10.0 * k / (n_steps - 1) for k in range(n_steps)]

for k, rdb in enumerate(ratios_db):
    a_lo = 0.4
    # At 9937.5 Hz, Butter4 HPF(7k) + Butter2 LPF(13k) has gain ~ 0.85; just sweep linearly in dB
    a_hi = a_lo * (10.0 ** ((rdb + 1.5) / 20.0))
    base = k * blk_per_step * 512
    for i in range(blk_per_step * 512):
        v = a_lo * math.sin(2.0 * math.pi * f_lo * i / sr) + a_hi * math.sin(2.0 * math.pi * f_hi * i / sr)
        buf[(base + i) * 2] = v
        buf[(base + i) * 2 + 1] = v

out = oracle.run_box(box, buf, 2, block_size=512, overrides=ov)
print(f"Ran {total_frames} frames OK.")
for k, rdb in enumerate(ratios_db):
    # Take LAST block of step k (fully settled!)
    b_start = ((k + 1) * blk_per_step - 1) * 512
    xs = [buf[(b_start + i) * 2] for i in range(512)]
    ys = [out[(b_start + i) * 2] for i in range(512)]
    sf_est, hits = recover_sf(xs, ys)
    if hits:
        sf_h = u2f(hits[len(hits)//2])
        D_req = 2.0 * (20.0 * math.log10(sf_h / ONE)) - 30.0
        D0 = struct.unpack("f", struct.pack("f", D_req))[0]
        s_ex = (10.0 ** (0.5 * (D0 + 30.0) / 20.0)) * ONE
        ulp = u2f(f2u(s_ex) + 1) - struct.unpack("f", struct.pack("f", s_ex))[0]
        err = (sf_h - s_ex) / ulp
        print(f"step={k:2d} target={rdb:6.2f} hits={len(hits)} sf=0x{hits[len(hits)//2]:08x} D0={D0:11.6f} err_vs_dpow={err:+.3f} ULP")
    else:
        print(f"step={k:2d} target={rdb:6.2f} sf_est={sf_est:.8f} NO HIT")
