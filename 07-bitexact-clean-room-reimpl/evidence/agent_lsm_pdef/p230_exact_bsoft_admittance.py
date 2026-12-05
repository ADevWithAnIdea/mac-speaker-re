import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0
ps = oracle.get_box_params("AID37_general", "LSM")
ov_tmp = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0),
]
b6 = 6144; b18 = 18*1024; P0 = 1034*1024
rdc, bl, mms_g, rms, kms = ps[b6+1]["val"], ps[b6+4]["val"], ps[b6+5]["val"], ps[b6+6]["val"], ps[b6+7]["val"]
rle2, le, le2 = ps[b6+15]["val"], ps[b6+16]["val"], ps[b6+17]["val"]
vfs = ps[P0+0]["val"]
rth_vc, tau_vc, rth_mag, tau_mag, t_amb = ps[b18+3]["val"], ps[b18+4]["val"], ps[b18+5]["val"], ps[b18+6]["val"], ps[b18+7]["val"]
t_soft = ps[P0+4]["val"] # 120.0 C

# Pure linear heating (g=1.0 exact!) until T_vc >= t_soft:
# T_vc(b) = t_amb + P * [rth_vc*(1 - exp(-b*dt/tau_vc)) + rth_mag*(1 - exp(-b*dt/tau_mag))]
# So P_exact(b_soft) = (t_soft - t_amb) / [rth_vc*(1 - exp(-t/tau_vc)) + rth_mag*(1 - exp(-t/tau_mag))]!
dt = 256.0 / SR
def p_from_bsoft(b):
    # Note: 352-sample delay -> block index of trigger is b - 1 (approx); we check ratio across freqs so delay cancels!
    t = (b - 1) * dt
    denom = rth_vc * (1.0 - math.exp(-t / tau_vc)) + rth_mag * (1.0 - math.exp(-t / tau_mag))
    return (t_soft - t_amb) / denom

vrms2 = 0.5 * (0.85 * vfs) ** 2
mms = mms_g * 1e-3

print("=== Pure linear heating b_soft (g == 1.0 exact!) across freqs ===")
print(f"{'case':>18s} | {'b_sft':>5s} | {'Y_or':>8s} | {'Re(Yc)':>8s} | {'|Yc|':>8s} | {'Re(Ybil)':>8s} | {'|Ybil|':>8s} | {'Re(Y12k)':>8s} | {'Y_or/ReYc':>9s}")
Nt = int(3.0 * SR)
cases = [
    ("100Hz", 100.0, []),
    ("200Hz", 200.0, []),
    ("521Hz", 521.0, []),
    ("1000Hz", 1000.0, []),
    ("2500Hz", 2500.0, []),
    ("5000Hz", 5000.0, []),
    ("10000Hz", 10000.0, []),
    ("5k Le=62 Le2=0", 5000.0, [("LSM", b6+16, 62e-6), ("LSM", b6+17, 0.0)]),
    ("5k Le=150 Le2=0", 5000.0, [("LSM", b6+16, 150e-6), ("LSM", b6+17, 0.0)]),
]
for lbl, f, extra in cases:
    x = array.array("f", [0.0] * (Nt * 4))
    for i in range(Nt): x[i*4] = 0.85 * math.sin(2.0 * math.pi * f * i / SR)
    yu = oracle.deinterleave(oracle.run_box("LSM", x, in_ch=4, block_size=256, protection="off", overrides=[("LSM", 1048587, 0.0)]), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", x, in_ch=4, block_size=256, protection="default", overrides=ov_tmp + extra), 4)[0]
    bs = -1
    for b in range(5, Nt//256):
        i0, i1 = b*256, (b+1)*256
        g = math.sqrt(sum(yo[k]**2 for k in range(i0,i1)) / max(sum(yu[k]**2 for k in range(i0,i1)), 1e-12))
        if g < 0.999: bs = b; break
    yor = p_from_bsoft(bs) / vrms2 if bs > 0 else 0.0
    le_c = 150e-6 if "150" in lbl else le
    le2_c = 0.0 if "Le2=0" in lbl else le2
    w = 2*math.pi*f; s_c = 1j*w
    z = complex(math.cos(w/SR), math.sin(w/SR))
    s_bil = 2*SR*(z-1)/(z+1)
    def y_of(s):
        zm = (bl*bl*s)/(mms*s*s + rms*s + kms)
        zl = s*le_c + ((s*le2_c*rle2)/(s*le2_c + rle2) if le2_c > 0 else 0.0)
        return 1.0 / (rdc + zm + zl)
    yc = y_of(s_c); ybil = y_of(s_bil)
    # Check 1-pole RL without bilinear warping at 12kHz? No, check Re(Yc) with R_vc(T) or scaled Le!
    # Also check Re(Y) with exact I^2 * R_dc vs Re(V*I*)!
    print(f"{lbl:>18s} | {bs:5d} | {yor:8.5f} | {yc.real:8.5f} | {abs(yc):8.5f} | {ybil.real:8.5f} | {abs(ybil):8.5f} | {abs(yc)**2*rdc:8.5f} | {yor/yc.real:9.4f}")
