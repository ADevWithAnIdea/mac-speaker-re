import sys, array, struct, math
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]
def f32(x): return u2f(f2u(x))

c1 = u2f(0x3f818043)
c3 = u2f(0x3e1d1a7f)

# Pure 50 Hz sine (killed >160 dB by 7kHz 4th-order HPF -> rb/rf < 1e-8 -> d_blk = -120.0 EXACTLY!)
# Wait: even simpler, DC = 0.5! 7kHz HPF kills DC to EXACT ZERO (0.0f)!!
# Wait: on block 0, DC has a step transient in the HPF! So skip DC — wait: after 50 samples, 7kHz HPF transient decays to 0!
# Better: use pure 0.0 for blocks 0..k-1, and on block k use 0.5? No, step transient at start of block k has HF energy!
# Use a smooth low-freq sine: 0.5 * sin(2*pi*20*t/48000) with smooth ramp? Even simpler: 0.5 * sin(2*pi*50*t/48000)!
# Wait: at t=0, sin(0)=0, derivative is small (2*pi*50/48000 = 0.0065). Let's use sin^4 window or just check 50 Hz!
# Actually: 0.5 * (1 - cos(2*pi*t/N)) / 2? No, just 0.5 * sin(2*pi*30*t/48000) starts at 0 with C0 continuity;
# by block 2 (t>=1024), 7kHz HPF transient is <1e-30!
# Even better: use 0.0 for blocks 0..10 and check! No, we need nonzero x to observe sf!
# With x[n] = 0.5 * sin(2*pi*30*n/48000), at n=0 x=0, slope=0.00196 -> HPF impulse is ~1e-4 at n=0..20, decays to 0 by n=60!
# Wait: on block 0, that tiny transient makes rb ~ 1e-5, which affects blk 0!
# To have EXACT ZERO rb on ALL blocks: start with a 30 Hz sine? No, start with x = 0 for blocks 0..1, then ramp?
# WAIT: we KNOW the exact HPF impulse response, OR just check bs=64 with pure 0.0 for blocks 0..20, then 100 Hz?
# Wait: if we use x = [0.5]*N (pure DC = 0.5), on block 0 the step gives some rb, then on blocks 1..40 rb == 0.0f EXACTLY!
# Let's check bs=128 with DC=0.5 for 30 blocks -> blocks 1..30 have EXACT rb = 0.0f!

box = "ControlFreakLF"
ov = [(box, 1, 0), (box, 14, 0), (box, 16, 1), (box, 10, 1), (box, 17, 12.0), (box, 19, 0.0)]

for bs in [64, 128, 256, 512]:
    nblk = 4096 // bs
    # Use constant DC = 0.5 across ALL blocks: on blk 0 HPF rings, by blk 1 (or blk 2 for bs=64) rb == 0!
    # Wait: for bs=64, 7kHz HPF decays to 1e-7 in ~40 samples -> by blk 2 rb < 1e-10!
    # Actually let's use DC = 1.0 so cubic term is HUGE (exact sf extraction to 0 ULP!)
    x = array.array("f", [1.0] * (2 * 4096))
    y = oracle.run_box(box, x, 2, block_size=bs, overrides=ov)
    print(f"\n=== bs={bs} (DC=1.0) ===")
    for b in range(nblk):
        v = y[2 * (b * bs + bs - 1)]
        # Solve v = (c1*sf - c3*sf^3) / sf = c1 - c3*sf^2 -> sf = sqrt((c1 - v) / c3)
        sf_est = math.sqrt(max(0.0, (c1 - v) / c3))
        # Refine exact float32 sf that reproduces v via vDSP_vpoly (Horner fma):
        u0 = f2u(sf_est)
        best_u = u0
        for du in range(-5, 6):
            sf = u2f(u0 + du)
            # Horner: ((-c3 * sf) * sf + c1) * sf / sf
            # Wait: x = 1.0 -> u = sf -> poly = fma(fma(-c3, sf, 0)*sf, ..., c1)*sf -> wait just check!
            yv = f32(f32(f32(f32(-c3 * sf) * sf) + c1) * sf)
            yv = f32(yv * f32(1.0 / sf))
            if f2u(yv) == f2u(v):
                best_u = u0 + du
                break
        sf_or = u2f(best_u)
        s_db = 20.0 * math.log10(sf_or / (1.0 + 1e-6))
        D_or = 2.0 * s_db - 30.0
        if -39.9 < D_or < -30.1:
            print(f"  blk {b:2d}: y={f2u(v):08x} sf_or={best_u:08x} ({sf_or:.9f}) s_db={s_db:.7f} D_or={D_or:.7f}")
