"""Step 55:
1) Measure EXACT r_ref (smoother pole) & d_floor using PURE ZEROS (zero filter involvement!)
   at bs=512, bs=256, bs=128, bs=1!
2) Inspect the 1 single diff in blk 7 AND the exact diffs on full_[-3.5, +3.5] with c3=0x3e1d1a7f!
"""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

S_safe = f32(1.0 + f32(1e-6))       # 0x3f800008
inv_S  = f32(1.0 / S_safe)          # 0x3f7ffff0
c1     = u2f(0x3f818043)
cl     = f32(2.965)
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

# =========================================================================
# 1. PURE-ZERO PROBE OF EXACT r_blk & d_floor AT bs = 512, 256, 128!
# =========================================================================
print("=== 1. PURE-ZERO PROBE OF EXACT r_blk & d_floor ===")
# Feed K blocks of pure zeros, then 1 block with DC = 0.5 (d_blk = -120 dB still! Wait: DC has 0 energy after 7k HPF,
# and rms_full = 0.5 -> rat = 1e-12 / (0.5 + 1e-6) = 2e-12 < 1e-6 -> d_blk = -120 dB!!
# Wait: does DC = 0.5 give d_blk = -120 dB or -114 dB? On pure zeros, rms_full = 0 -> rat = 1e-12 / 1e-6 = 1e-6 -> -120 dB!
# On DC = 0.5, rms_full = 0.5 -> rat = 1e-12 / 0.5 -> clamped to -120 dB? Let's test BOTH DC = 0.5 AND DC = 0.001 + spike!)
# Actually, let's put DC = 0.5 on the LAST block (k = 2, so total 3 blocks of 512 = 1536 frames):
#   Wait: on block 2 (0-indexed), after 2 blocks of zeros + 1 block of DC=0.5 (note: step from 0 to 0.5 at block 2 DOES excite the 7k HPF!!)!
#   AHA! Watch out! A step from 0 to 0.5 has broadband energy -> excites 7k HPF!
#   Instead: put a 500 Hz sine of amplitude 0.5? No, even cleaner: put pure zeros on blocks 0, 1, 2 (3 blocks -> D ≈ -32.86 dB),
#   and check block 2 with a TINY signal? No, if we use a smooth 100 Hz sine of amp 0.5 from frame 0, 7k HPF attenuates 100 Hz by >140 dB!
#   Wait: at t=0 a 100 Hz sine sin(2*pi*100*t/48000) starts smoothly at 0 with derivative 0.013, let's check both pure zeros + 1-sample readout!
#   EVEN BETTER: On pure zeros for blocks 0, 1, and on block 2 put ONLY x[511] = 1.0? No, impulse excites 7k HPF!
#   Wait: we can just put x[i] = 1.0 * (1 - cos(2*pi*i/511))/2 (Hann pulse!) on block 2 — 7k HPF attenuates a 512-sample Hann pulse by >120 dB!!
for bs in [512, 256, 128]:
    n_z = 1024 // bs # 1024 frames of pure zeros -> D(1024) = -120*(1 - r^n_z) ≈ -23.05 dB; next 512 frames -> -32.86 dB!
    # Wait: let's measure at total frames = 1536 (so n_blks = 1536//bs) using a smooth Hann window of peak 0.5 on the LAST block!
    # Wait: on 1536 frames: 1024 zeros + 512 Hann (for bs=512, that's blk 2; for bs=256, blk 5; for bs=128, blk 11)!
    # Even simpler: 1536 frames of 0.5 * (sin(pi * i / 1536))^4! (C^3 smooth, starts at 0 with 0 deriv, 0 2nd deriv, 0 3rd deriv -> ZERO 7k HPF energy!!)
    N = 2048
    s = array.array("f", [0.0]*(N*2))
    for i in range(N):
        v = f32(0.5 * (math.sin(math.pi * i / N) ** 4))
        s[i*2] = v; s[i*2+1] = v
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=bs, overrides=ov_sat)
    # Read S_ref on the block starting at frame 1536 (where v ≈ 0.14..0.5 -> wait, peak is at i=1024 where v=0.5; at i=1536, v=0.125)!
    # Wait: peak at i=1280..1792: use 0.5 * (sin(pi * i / 3072))^4 so at i=1536, v = 0.5!
    N = 3072
    s = array.array("f", [0.0]*(N*2))
    for i in range(N):
        v = f32(0.5 * (math.sin(math.pi * i / N) ** 4))
        s[i*2] = v; s[i*2+1] = v
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=bs, overrides=ov_sat)
    # Measure exact S_ref on the block containing frame 1536 (blk = 1536//bs)!
    blk = 1536 // bs
    st = blk * bs
    c3 = u2f(0x3e1d1a7f)
    ss = []
    for i in range(st, st + bs):
        x = s[i*2]; y = r[i*2]
        if abs(x) > 0.2:
            v = (c1*x - y) / (c3*(x**3))
            if v > 0: ss.append(math.sqrt(v))
    S_est = sum(ss)/len(ss)
    # Refine exact uint32 S_ref!
    u0 = f2u(f32(S_est))
    best = (999999, u0)
    for ds in range(-32, 33):
        sv = u2f(u0 + ds); isv = f32(1.0 / sv)
        d = 0
        for i in range(st, st + bs):
            u = f32(s[i*2] * sv)
            w = f32(u * f32(c1 - f32(c3 * f32(u * u))))
            if f2u(f32(w * isv)) != f2u(r[i*2]): d += 1
        if d < best[0]: best = (d, u0 + ds)
    S_ex = u2f(best[1])
    s_db = 20*math.log10(S_ex / float(S_safe))
    D_ex = 2*s_db - 30.0
    # After (blk + 1) blocks of pure -120 dB (total T = (blk + 1)*bs samples),
    # compare D_ex vs -120 * (1 - exp(-T / 4800))!
    T_samp = (blk + 1) * bs
    D_pred = -120.0 * (1.0 - math.exp(-T_samp / 4800.0))
    # Infer exact effective tau from D_ex = -120 * (1 - exp(-T_samp / (tau*48000)))!
    tau_eff = -T_samp / (48000.0 * math.log(1.0 + D_ex / 120.0))
    print(f"  bs={bs:3d} (blk={blk:2d}, T={T_samp}): diffs={best[0]:2d}/{bs}, S={hex(best[1])}, D_ex={D_ex:+.7f} dB, D_pred={D_pred:+.7f} dB, err={D_pred-D_ex:+.7f} dB, tau_eff={tau_eff:.8f}")

# =========================================================================
# 2. INSPECT THAT 1 DIFF IN blk 7 & THE DIFFS ON [-2.9, +2.9] WITH c3=0x3e1d1a7f!
# =========================================================================
print("\n=== 2. INSPECT THE 1 DIFF IN blk 7 & [-2.9, +2.9] DIFFS ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
in_lf = oracle.interleave([chs_in[0][:8192], chs_in[1][:8192]])
ov_lf_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
r_lf = oracle.run_box("ControlFreakLF", in_lf, 2, block_size=512, overrides=ov_lf_sat)

c3 = u2f(0x3e1d1a7f)
st7 = 7 * 512
for i in range(st7*2, (st7+512)*2):
    x = in_lf[i]
    u = f32(x * S_safe)
    w = f32(u * f32(c1 - f32(c3 * f32(u * u))))
    y = f32(w * inv_S)
    if f2u(y) != f2u(r_lf[i]):
        print(f"  blk7 diff at i={i}: x={x:+.10f} ({hex(f2u(x))}), ref={r_lf[i]:+.10f} ({hex(f2u(r_lf[i]))}), pred={y:+.10f} ({hex(f2u(y))}), du={f2u(r_lf[i])-f2u(y):+d}")

xs_fs = [f32(-3.5 + 7.0 * i / 511.0) for i in range(512)]
s_fs = array.array("f", [0.0]*(512*2))
for i, x in enumerate(xs_fs): s_fs[i*2] = x; s_fs[i*2+1] = x
r_fs = oracle.run_box("ControlFreakLF", s_fs, 2, block_size=512, overrides=ov_sat)

print("\n  Check [-2.9, +2.9] with c3=0x3e1d1a7e, 0x3e1d1a7f, 0x3e1d1a80 (ALL modes):")
for c3_hex in [0x3e1d1a7e, 0x3e1d1a7f, 0x3e1d1a80]:
    c3t = u2f(c3_hex)
    for use_fma in [False, True]:
        d_cnt = 0; max_u = 0; max_abs = 0.0; first_d = None
        for idx in range(42, 470):
            u = f32(xs_fs[idx] * S_safe)
            u2 = f32(u * u)
            w = f32(u * f32(-float(c3t)*float(u2) + float(c1))) if use_fma else f32(u * f32(c1 - f32(c3t * u2)))
            y = f32(w * inv_S)
            r = r_fs[idx*2]
            du = abs(f2u(y) - f2u(r))
            if du > 0:
                d_cnt += 1
                if du > max_u: max_u = du
                if abs(y - r) > max_abs: max_abs = abs(y - r)
                if first_d is None: first_d = (idx, u, r, y, f2u(r)-f2u(y))
        print(f"    c3={hex(c3_hex)} fma={int(use_fma)}: diffs={d_cnt:3d}/428, max_ulp={max_u:4d}, max_abs={max_abs:.2e}, first={first_d}")
