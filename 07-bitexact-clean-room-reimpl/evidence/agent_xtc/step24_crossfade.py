"""Step 24: Extract exact h_old(0..94), exact crossfade g(t) for t=0..5216, and explain bs=256 vs bs=512 at 5121..5210!"""
import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def make_imp(n, pos, ch=0):
    b = array.array("f", [0.0]) * (n * 2)
    b[pos * 2 + ch] = 1.0
    return b

# 1. Extract h_new (steady state at 10240) and impulse responses at t=0, 1000, 2400, 4608, 4704, 4800, 5120!
N = 12288
o_ss = oracle.run_box("XTC", make_imp(N, 10240, 0), in_ch=2, block_size=512)
hL_new, hR_new = oracle.deinterleave(o_ss, 2)
hL_new = list(hL_new[10240:10240+95])
hR_new = list(hR_new[10240:10240+95])

# Impulse at t=0 -> y(k) = (1 - g(k)) * h_old[k] + g(k) * h_new[k]
# Impulse at t=512 -> y(512+k) = (1 - g(512+k)) * h_old[k] + g(512+k) * h_new[k]
# From TWO impulses (t=0 and t=512), we can solve for BOTH h_old[k] AND g(t) independently!!
o0 = oracle.run_box("XTC", make_imp(N, 0, 0), in_ch=2, block_size=512)
L0, R0 = oracle.deinterleave(o0, 2)
o512 = oracle.run_box("XTC", make_imp(N, 512, 0), in_ch=2, block_size=512)
L512, R512 = oracle.deinterleave(o512, 2)

# Print peak of L0[0..94]!
pk0 = max(range(95), key=lambda k: abs(L0[k]))
print(f"Impulse at t=0: peak at k={pk0}, L0[pk0]={L0[pk0]:+.9f}, R0[pk0]={R0[pk0]:+.9f}")
print("L0[40..55]:", [f"{k}:{L0[k]:+.6f}" for k in range(40, 56)])
print("R0[40..55]:", [f"{k}:{R0[k]:+.6f}" for k in range(40, 56)])

# Solve g(t) assuming g(t) = t / 4800 (or check exact ratio (L(t+k) - L(t0+k)) / (h_new[k] - h_old[k])!)
# Wait: at k=47 (where h_old has its huge peak ~0.97 and h_new is small), let's measure L(pos+47) for pos = 0, 1, 2, 10, 512, 1024, 4608, 4750, 4751, 4752, 4753, 4754!
print("\n=== Tracking peak k=47 across pos (so output sample t = pos + 47) ===")
# Wait: let's track k=10 for pos = 4785..4795 (so t = pos+10 = 4795..4805!)
for pos in [0, 1, 2, 10, 512, 1024, 2400, 4785, 4788, 4789, 4790, 4791, 4792, 4795, 4800, 5110, 5120]:
    o = oracle.run_box("XTC", make_imp(N, pos, 0), in_ch=2, block_size=512)
    L, R = oracle.deinterleave(o, 2)
    t = pos + 10
    print(f"  pos={pos:4d} (t=pos+10={t:4d}): L[t]={L[t]:+.9f} R[t]={R[t]:+.9f} | L[pos+47]={L[pos+47]:+.9f}")

# Check exact h_old by extrapolating back from pos=0 and pos=512 using dg = 512/4800:
# If g(t) = t / 4800, then L512[512+k] - L0[k] = (512/4800) * (h_new[k] - h_old[k])
# => h_old[k] = h_new[k] - (4800/512) * (L512[512+k] - L0[k])!
hL_old = [hL_new[k] - (4800.0/512.0) * (L512[512+k] - L0[k]) for k in range(95)]
hR_old = [hR_new[k] - (4800.0/512.0) * (R512[512+k] - R0[k]) for k in range(95)]

# Check if h_old is literally Default XTC with gd_pct = 50% (delay = 47)!!
o_gd50 = oracle.run_box("XTC", make_imp(N, 10240, 0), in_ch=2, block_size=512, overrides=[("XTC", 14, 50.0)])
L50, R50 = oracle.deinterleave(o_gd50, 2)
hL_50 = list(L50[10240:10240+95])
hR_50 = list(R50[10240:10240+95])
print("\nCompare extrapolated h_old vs XTC(gd_pct=50%):")
print("  max|hL_old - hL_50| =", max(abs(a-b) for a,b in zip(hL_old, hL_50)))
print("  max|hR_old - hR_50| =", max(abs(a-b) for a,b in zip(hR_old, hR_50)))
print("  hL_old[47]=", hL_old[47], "hL_50[47]=", hL_50[47])
print("  hL_old[0..5]=", [round(x,7) for x in hL_old[:6]])
print("  hL_50[0..5] =", [round(x,7) for x in hL_50[:6]])

# Also check if h_old is XTC with BypassMode=0? No, BypassMode=0 at pos=10240 was delta[0]!
# Check what g(t) is for t = 0..4810 using L0[k] = (1-g(k))*h_old[k] + g(k)*h_new[k] vs hL_old!
# Even cleaner: feed a 1500 Hz Side sine (L=+sin, R=-sin) and compare against y_old and y_new!
# Wait: first check what h_old ACTUALLY IS by checking its peak, DC sum, and comparing with default params!
print("  sum(hL_old)=", sum(hL_old), "sum(hR_old)=", sum(hR_old))
print("  hL_old[45..50]=", [round(x,7) for x in hL_old[45:51]])
print("  hR_old[45..50]=", [round(x,7) for x in hR_old[45:51]])

# Compare with XTC(def params: lp=10000, lp_o=4, hp=900, hp_o=2, tuk=1.0, gd=50, mix=75)?
o_defp = oracle.run_box("XTC", make_imp(N, 10240, 0), in_ch=2, block_size=512, overrides=[
    ("XTC", 4, 10000.0), ("XTC", 5, 4.0), ("XTC", 6, 900.0), ("XTC", 7, 2.0),
    ("XTC", 13, 1.0), ("XTC", 14, 50.0), ("XTC", 18, 75.0), ("XTC", 20, 75.0),
])
Ldp, Rdp = oracle.deinterleave(o_defp, 2)
print("  max|hL_old - hL_defparams| =", max(abs(a-b) for a,b in zip(hL_old, Ldp[10240:10240+95])))
print("  max|hR_old - hR_defparams| =", max(abs(a-b) for a,b in zip(hR_old, Rdp[10240:10240+95])))

# Also check XTC(BypassMode=2 with NO overrides, vs gd=50, vs Mix=0% gd=50, vs default W with gd=50 and tuk=0.1988)!
for label, ov in [
    ("gd=50 only", [("XTC", 14, 50.0)]),
    ("gd=50, tuk=1.0", [("XTC", 14, 50.0), ("XTC", 13, 1.0)]),
    ("gd=50, Mix=0%", [("XTC", 14, 50.0), ("XTC", 18, 0.0), ("XTC", 20, 0.0)]),
    ("gd=50, Mix=75%", [("XTC", 14, 50.0), ("XTC", 18, 75.0), ("XTC", 20, 75.0)]),
    ("gd=50, Mix=100%", [("XTC", 14, 50.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]),
]:
    o = oracle.run_box("XTC", make_imp(N, 10240, 0), in_ch=2, block_size=512, overrides=ov)
    l, r = oracle.deinterleave(o, 2)
    print(f"  vs {label:20s}: maxL={max(abs(a-b) for a,b in zip(hL_old, l[10240:10240+95])):.3e} maxR={max(abs(a-b) for a,b in zip(hR_old, r[10240:10240+95])):.3e}")
