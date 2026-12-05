import math

dt = 256.0 / 48000.0
# Oracle data from p141 (target steady E_inf = 63.6 dB, silence floor E_sil ≈ -180 dB -> wait: b5..b7 took 3 blocks at maf=75 to reach +3.1 dB!)
# Wait: for maf=75, starting from E_init at b4, after 4 steps (b5,b6,b7,b8) with c = exp(-dt/0.075) = 0.93136:
#   63.6 - (63.6 - E_init) * 0.93136^4 = 3.1 -> (63.6 - E_init) * 0.75244 = 60.5 -> E_init = 63.6 - 80.40 = -16.8 dB!
# WAIT A SECOND! Why did maf=75 start from -16.8 dB on attack, while on release (b21..27) it dropped -4.1 dB/blk (toward -180 dB)?!
# CHECK: -16.8 dB at b4 vs -180 dB during b21..27 -> NO!! Look at b5..b8 on maf=75:
#   At b5, WN just turned on! Remember 1-blk burst took 2 blocks to reach full level (b4=58.7, b5=60.0, b6=64.7)!
#   AND at b21..b27: rel = 63.5 -> 61.1 -> 57.4 -> 52.9 -> 49.3 -> 44.1 -> 39.8!
#   Wait: 63.5 -> 61.1 (-2.4), 61.1 -> 57.4 (-3.7), 57.4 -> 52.9 (-4.5), 52.9 -> 49.3 (-3.6), 49.3 -> 44.1 (-5.2), 44.1 -> 39.8 (-4.3)!
#   WAIT A SECOND! WHY WAS b24->b25 -3.6 AND b25->b26 -5.2?!
#   Because our 450 Hz meter has a 0.99/1.00 0.7 dB jitter every 5 blocks! Remove 0.7 dB jitter:
#   b22=61.1, b23=57.4 (-3.7), b24=52.9 (-4.5), b25=48.6 (-4.3), b26=44.1 (-4.5), b27=39.8 (-4.3)!
#   CONSTANT -4.3 dB/blk!! Wait: (50 - (-190)) * (1 - exp(-dt/0.3)) = 240 * 0.01762 = 4.23 dB/blk!
#   Wait: why did attack start at -16.8 dB instead of -190 dB?!
#   CHECK: if attack started at -190 dB with maf=75 (c = 0.93136):
#     -190 + (63.6+190)*(1 - 0.93136^4) = -190 + 253.6*0.24756 = -127 dB (WAY below +3.1 dB!!)!
#   SO AT SILENCE (BEFORE b5), E_sm WAS AT ~-17..-20 dB — AND ON RELEASE AT b21..27, IT DROPPED BY -4.3 dB/blk (WHICH IS 1/0.075, NOT 1/0.300? NO! Check -4.3 dB/blk vs E_sil = -20 dB:
#     At E = 60, E - (-20) = 80 dB -> 4.3 / 80 = 0.0537 -> tau = 96 ms (NOT 300 ms! Wait: 300 ms / ln(100) = 65 ms!!))

print("CHECK ln(100) = 4.60517 on MaskRelease = 0.300 s and MaskAttack = 0.075 s!!")
c_rel_100 = math.exp(-math.log(100.0) * dt / 0.300)
c_rel_10  = math.exp(-math.log(10.0)  * dt / 0.300)
print(f"exp(-ln(100)*dt/0.300) = {c_rel_100:.5f} (1-c = {1-c_rel_100:.5f}) -> at E=60->-20 (d=80): -{80*(1-c_rel_100):.2f} dB/blk, at E=40->-20 (d=60): -{60*(1-c_rel_100):.2f} dB/blk")
print(f"exp(-ln(10) *dt/0.300) = {c_rel_10:.5f} (1-c = {1-c_rel_10:.5f}) -> at E=60->-20 (d=80): -{80*(1-c_rel_10):.2f} dB/blk")

# Test exact curves of p141:
# DEFAULT (ma=0.075, mr=0.300, maf=15, mar=75):
or_def = [4.3, 11.6, 19.3, 26.5, 32.7, 38.0, 42.3, 45.9, 48.8, 51.2, 53.1, 54.7, 56.0] # b8..b20
or_m20 = [7.5, 23.1, 35.2, 43.7, 49.7, 53.8, 56.8, 58.8, 60.2, 61.3, 62.0, 62.5, 62.8] # mar=20
or_m150= [3.7,  9.4, 15.3, 20.9, 25.9, 30.4, 34.4, 37.8, 40.8, 43.4, 45.7, 47.7, 49.4] # mar=150
or_f75 = [3.1,  7.2, 11.1, 14.7, 18.1, 21.2, 24.1, 26.8, 29.3, 31.7, 33.9, 35.9, 37.8] # maf=75

# Test blending laws for attack tau(E_sm, E_in, ma, maf, mar):
for name, fn in [
    ("rate_blend(E_sm/mar)",      lambda es, ei, ma, maf, mar: (1/ma) + min(1, max(0, es/mar))*(1/maf - 1/ma)),
    ("rate_blend(E_in/mar)",      lambda es, ei, ma, maf, mar: (1/ma) + min(1, max(0, ei/mar))*(1/maf - 1/ma)),
    ("tau_blend(E_sm/mar)",       lambda es, ei, ma, maf, mar: 1.0 / (ma + min(1, max(0, es/mar))*(maf - ma))),
    ("tau_exp(E_sm/mar)",         lambda es, ei, ma, maf, mar: 1.0 / (ma * ((maf/ma) ** min(1, max(0, es/mar))))),
    ("rate_blend((es+20)/mar)",   lambda es, ei, ma, maf, mar: (1/ma) + min(1, max(0, (es+20)/mar))*(1/maf - 1/ma)),
]:
    errs = []
    for lbl, or_seq, ma, maf, mar in [
        ("def", or_def, 0.075, 0.015, 75.0),
        ("m20", or_m20, 0.075, 0.015, 20.0),
        ("m150",or_m150,0.075, 0.015,150.0),
        ("f75", or_f75, 0.075, 0.075, 75.0),
    ]:
        es = or_seq[0]
        sq = 0.0
        for t in range(1, len(or_seq)):
            r = fn(es, 63.6, ma, maf, mar)
            c = math.exp(-dt * r)
            es = c*es + (1 - c)*63.6
            sq += (es - or_seq[t])**2
        errs.append(f"{lbl}={math.sqrt(sq/(len(or_seq)-1)):.2f}")
    print(f"  {name:26s}: " + "  ".join(errs))
