"""p278: Deep dive into the 4 exact discrepancies:
  1. speech b=152..168 & music_synth b=760..802 (rise-unlock signal!)
  2. system_sounds b=960..1060 (exact block where dG jumps to +0.0516 dB)
  3. speech bs=256 b=844..858 (sample-by-sample gain trajectory at b=851)
  4. B3 step-down & step-up rise-unlock lock level (-15.34208 vs -15.33227, -23.32233 vs -23.34419)
"""
import array
import math
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000

def inv_curve_L(g_lin: float, T=-12.0, M=8.0, U=9.0, D=10.0, h=5.5) -> float:
    gdb = 20.0 * math.log10(max(g_lin, 1e-12))
    def pwl(L):
        if L <= T - (M + U): return M
        if L <= T: return -(M / (M + U)) * (L - T)
        return -((abs(T) - D) / abs(T)) * (L - T)
    def bs3(u):
        a = abs(u)
        if a < 1.0: return 2.0/3.0 - a*a + 0.5*a*a*a
        if a < 2.0: t = 2.0 - a; return t*t*t/6.0
        return 0.0
    def f(L):
        k0 = int(math.floor((L - T) / h))
        return sum(pwl(T + k*h) * bs3((L - (T + k*h))/h) for k in range(k0-1, k0+3))
    lo, hi = -70.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def gain_db_by_block(y: array.array, x: array.array, bs: int) -> list[float]:
    n_blk = (len(x) // 2) // bs
    out = []
    for b in range(n_blk):
        s0 = max(144, b * bs + bs // 2)
        s1 = (b + 1) * bs
        num = den = 0.0
        for i in range(s0, s1):
            xl, xr = x[2 * (i - 144)], x[2 * (i - 144) + 1]
            yl, yr = y[2 * i], y[2 * i + 1]
            num += yl * xl + yr * xr
            den += xl * xl + xr * xr
        out.append(20.0 * math.log10(max(num / den, 1e-12)) if den > 1e-14 else float("nan"))
    return out

# 1. system_sounds b=960..1060
print("=== 1. system_sounds (bs=512) b=960..1060 ===")
cap = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
xin = oracle.read_f32(cap / "00_in.f32")
ref = oracle.read_f32(cap / "01_Norm.f32")
prd = Stage01Norm.from_introspect("Norm").process_interleaved(xin, 2, 512)
gr = gain_db_by_block(ref, xin, 512)
gp = gain_db_by_block(prd, xin, 512)
for b in range(960, 1060):
    s0, s1 = b * 512, (b + 1) * 512
    px = sum(xin[2*i]**2 + xin[2*i+1]**2 for i in range(s0, s1)) / 512
    lx = 10.0 * math.log10(max(px, 1e-18))
    if not math.isnan(gr[b]) or b in (1000, 1020, 1040, 1050, 1051):
        dg = gp[b] - gr[b] if not math.isnan(gr[b]) else float("nan")
        if b < 985 or b >= 1045 or (not math.isnan(dg) and abs(dg) > 0.005):
            print(f"  b={b:4d} (k4={b/8:6.2f}): L_in={lx:7.2f} G_ref={gr[b]:8.5f} G_prd={gp[b]:8.5f} dG={dg:+8.5f}")

# 2. music_synth b=750..802
print("\n=== 2. music_synth (bs=512) b=750..802 ===")
cap = oracle.CAPTURES_DIR / "music_synth_v100_Poff"
xin = oracle.read_f32(cap / "00_in.f32")
ref = oracle.read_f32(cap / "01_Norm.f32")
prd = Stage01Norm.from_introspect("Norm").process_interleaved(xin, 2, 512)
gr = gain_db_by_block(ref, xin, 512)
gp = gain_db_by_block(prd, xin, 512)
for b in range(750, 803):
    s0, s1 = b * 512, (b + 1) * 512
    px = sum(xin[2*i]**2 + xin[2*i+1]**2 for i in range(s0, s1)) / 512
    lx = 10.0 * math.log10(max(px, 1e-18))
    dg = gp[b] - gr[b]
    print(f"  b={b:4d} (k4={b/8:6.2f}, %4096={(b*512)%4096:4d}): L_in={lx:7.2f} G_ref={gr[b]:8.5f} G_prd={gp[b]:8.5f} dG={dg:+8.5f}")

# 3. speech bs=256 b=846..858 (also compare with speech bs=512 b=423..429!)
print("\n=== 3. speech bs=256 (b=846..858) vs bs=512 (b=423..429) ===")
cap = oracle.CAPTURES_DIR / "speech_v100_Poff"
xin = oracle.read_f32(cap / "00_in.f32")
ref512 = oracle.read_f32(cap / "01_Norm.f32")
prd512 = Stage01Norm.from_introspect("Norm").process_interleaved(xin, 2, 512)
ref256 = oracle.run_box("Norm", xin, 2, block_size=256)
prd256 = Stage01Norm.from_introspect("Norm").process_interleaved(xin, 2, 256)
gr5 = gain_db_by_block(ref512, xin, 512)
gp5 = gain_db_by_block(prd512, xin, 512)
gr2 = gain_db_by_block(ref256, xin, 256)
gp2 = gain_db_by_block(prd256, xin, 256)
print("  --- bs=512 b=420..432 ---")
for b in range(420, 433):
    s0, s1 = b * 512, (b + 1) * 512
    px = sum(xin[2*i]**2 + xin[2*i+1]**2 for i in range(s0, s1)) / 512
    lx = 10.0 * math.log10(max(px, 1e-18))
    print(f"  b512={b:4d} (s={s0:6d}): L_in={lx:7.2f} G_ref={gr5[b]:8.5f} G_prd={gp5[b]:8.5f} dG={gp5[b]-gr5[b]:+8.5f}")
print("  --- bs=256 b=844..860 ---")
for b in range(844, 861):
    s0, s1 = b * 256, (b + 1) * 256
    px = sum(xin[2*i]**2 + xin[2*i+1]**2 for i in range(s0, s1)) / 256
    lx = 10.0 * math.log10(max(px, 1e-18))
    print(f"  b256={b:4d} (s={s0:6d}): L_in={lx:7.2f} G_ref={gr2[b]:8.5f} G_prd={gp2[b]:8.5f} dG={gp2[b]-gr2[b]:+8.5f}")

# 4. Also check speech bs=128 and bs=64 around s=216576..219648!
print("  --- speech bs=128 around s=217088..219136 ---")
ref128 = oracle.run_box("Norm", xin, 2, block_size=128)
gr128 = gain_db_by_block(ref128, xin, 128)
for b in range(216832 // 128, 219648 // 128):
    print(f"  b128={b:4d} (s={b*128:6d}): G_ref128={gr128[b]:8.5f}")
