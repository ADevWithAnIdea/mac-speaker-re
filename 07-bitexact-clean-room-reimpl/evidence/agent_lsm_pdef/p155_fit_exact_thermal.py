"""Probe 155: Exact analytical fit of g_soft(T), hard ramp, and 2nd hard cut (b=396)!"""
import sys, math
from array import array

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0
BS = 256
DT = BS / SR
praw = oracle.get_box_params("AID37_general", "LSM")
pv = {k: v["val"] for k, v in praw.items()}

# 1. Exact fit of g_tgt(T) from p154 Part 4 data (using g_tgt(T_k) = g_{k-1}!)
# Wait: also remember during cooldown (p150 Part 4), g was 0.705 and dg/blk revealed g_target(T) directly!!
# Let's check cooldown g_target(T) = g + dg / alpha_slow where alpha_slow = 1 - exp(-ln(100)*DT/100) = 0.00024558!
print("=== 1. Check g_tgt(T) from BOTH heating (step crossings) AND cooldown (dg / alpha_slow)! ===")
alpha_slow = 1.0 - math.exp(-math.log(100.0) * DT / 100.0)
print(f"  alpha_slow = {alpha_slow:.8f}")

# Cooldown data from p150 Part 4 (1-node, T_soft=120, T_hard=135, T_head=5):
cool_pts = [
    (139.246, 0.704770, 0.0000443),
    (136.383, 0.705231, 0.0000526),
    (130.347, 0.706347, 0.0000585),
    (124.734, 0.707579, 0.0000643),
    (119.513, 0.708908, 0.0000683),
    (114.658, 0.710305, 0.0000707),
    (110.142, 0.711724, 0.0000710),
]
print("  Cooldown implied g_tgt (if linear release g += alpha*(g_tgt - g)):")
for T, g, dg in cool_pts:
    gt = g + dg / alpha_slow
    # Also check dB release: dg_db = alpha_slow * (gt_db - g_db)
    g_db = 20.0 * math.log10(g)
    dg_db = 20.0 * math.log10((g + dg) / g)
    gt_db = g_db + dg_db / alpha_slow
    print(f"    T={T:7.3f}C: lin_gtgt={gt:.5f}  db_gtgt={10**(gt_db/20):.5f} (gt_db={gt_db:+.4f}dB)")

# WAIT A SECOND! Look at db_gtgt vs lin_gtgt!!
# Let's also check heating points from p154 Part 4:
heat_sets = [
    ("amp=0.20 Ts=120 Th=135", 120.0, 135.0, [
        (126.826, 0.986793), (130.043, 0.976899), (132.539, 0.966861),
        (134.600, 0.956965), (136.331, 0.947232), (137.788, 0.937678),
    ]),
    ("amp=0.25 Ts=120 Th=135", 120.0, 135.0, [
        (127.212, 0.985749), (130.832, 0.975742), (133.566, 0.964918),
        (136.102, 0.954905), (138.442, 0.944414),
    ]),
    ("amp=0.25 Ts=110 Th=135", 110.0, 135.0, [
        (118.767, 0.985275), (122.711, 0.975162), (126.040, 0.965379),
        (128.822, 0.955203), (131.409, 0.945586), (133.808, 0.935785),
        (136.025, 0.925986), (138.069, 0.916316), (139.949, 0.906860),
    ]),
    ("amp=0.25 Ts=120 Th=145", 120.0, 145.0, [
        (129.288, 0.985757), (133.772, 0.975752), (137.282, 0.965282),
        (140.232, 0.955187), (142.939, 0.945560), (145.412, 0.935791),
        (147.663, 0.926124), (149.704, 0.916698),
    ]),
]

print("\n=== 2. Fit power law -ln(g_tgt) = c * (T - Ts)^p / (Th - Ts)^q ===")
for name, ts, th, pts in heat_sets:
    # Fit log(-ln(g)) = a + p * log(T - Ts)
    xs = [math.log(T - ts) for T, g in pts]
    ys = [math.log(-math.log(g)) for T, g in pts]
    mx = sum(xs)/len(xs); my = sum(ys)/len(ys)
    p_est = sum((x-mx)*(y-my) for x,y in zip(xs,ys)) / sum((x-mx)**2 for x in xs)
    a_est = my - p_est * mx
    c_est = math.exp(a_est)
    # Also test exact p = 1.5, 1.8, 2.0
    print(f"  {name:24s}: best p={p_est:.4f} c={c_est:.6g}  c*(Th-Ts)={c_est*(th-ts):.6g}  c*(Th-Ts)^p={c_est*((th-ts)**p_est):.6g}")

print("\n=== 3. WAIT A SECOND! Check if g_soft(T) is ACTUALLY sqrt(P_target(T) / P_in)!! ===")
# Compute P_target(T) = P_in * g_tgt^2 for amp=0.20 (P=0.8166W) vs amp=0.25 (P=1.2760W)!
rdc = pv[(7<<10)|1]; bl = pv[(7<<10)|4]; mms = pv[(7<<10)|5]*1e-3
rms = pv[(7<<10)|6]; kms = pv[(7<<10)|7]
rle2 = pv[(7<<10)|15]; le = pv[(7<<10)|16]; le2 = pv[(7<<10)|17]
w4 = 2.0*math.pi*4000.0
Ze = complex(rdc, 0.0) + (bl*bl)/complex(rms, w4*mms - kms/w4) + complex(0, w4*le) + (complex(0, w4*le2)*rle2)/(complex(0, w4*le2)+rle2)
vgain = pv[(1034+2)*1024]
P0 = ((vgain**2)/2.0) * (1.0/Ze).real
for name, amp, ts, th, pts in [
    ("amp=0.20", 0.20, 120.0, 135.0, heat_sets[0][3]),
    ("amp=0.25", 0.25, 120.0, 135.0, heat_sets[1][3]),
]:
    P_in = P0 * amp * amp
    print(f"  --- {name} (P_in={P_in:.4f}W, T_eq_unlim={50+140*P_in:.2f}C) ---")
    for T, g in pts:
        # Check what T_limit = T_amb + Rth*P_in*g^2 or T_ratio = (T - 50)/(T_target - 50)
        print(f"    T={T:7.3f} g={g:.5f}  (T-50)/(Th-50)={(T-50)/(th-50):.4f}  u=(T-Ts)/(Th-Ts)={(T-ts)/(th-ts):.4f}  (1-g)/u^2={(1-g)/((T-ts)/(th-ts))**2:.5f}  (1-g^2)/u^2={(1-g*g)/((T-ts)/(th-ts))**2:.5f}")
