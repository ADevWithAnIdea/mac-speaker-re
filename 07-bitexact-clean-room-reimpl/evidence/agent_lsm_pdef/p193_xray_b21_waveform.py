import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

cap_path = oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32"
x = oracle.read_f32(cap_path)
chs = oracle.deinterleave(x, 4)
Ns = 32 * 256
z = array.array("f", [0.0] * Ns)
x_sub = oracle.interleave([chs[0][:Ns], z, z, z])
ovs_base = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0)]
P0 = 1034 * 1024

unlim = oracle.deinterleave(oracle.run_box("LSM", x_sub, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off"), 4)[0]
r_def = oracle.deinterleave(oracle.run_box("LSM", x_sub, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ovs_base), 4)[0]
r_v02 = oracle.deinterleave(oracle.run_box("LSM", x_sub, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ovs_base+[("LSM", P0+9, 0.02)]), 4)[0]
r_ig0 = oracle.deinterleave(oracle.run_box("LSM", x_sub, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ovs_base+[("LSM", P0+23, 0.0)]), 4)[0]

def spec(sig, s0):
    out = []
    for k in range(1, 16):
        re = sum(sig[s0+n]*math.cos(2*math.pi*k*n/256) for n in range(256))
        im = sum(sig[s0+n]*math.sin(2*math.pi*k*n/256) for n in range(256))
        out.append((k*187.5, math.hypot(re, im)*2/256, math.degrees(math.atan2(-im, re))))
    return out

print("=== Spectrum at b=22 (unlim vs default vs VelLim=0.02 vs IgnLo=0) ===")
su = spec(unlim, 22*256); sd = spec(r_def, 22*256); sv = spec(r_v02, 22*256); si = spec(r_ig0, 22*256)
for i in range(8):
    f = su[i][0]
    mu = su[i][1]
    print(f"  f={f:6.1f}Hz: u={mu:.5f} | def={sd[i][1]:.5f}(g={sd[i][1]/(mu+1e-9):.3f}, dph={(sd[i][2]-su[i][2]+180)%360-180:+6.1f}) | v02={sv[i][1]:.5f}(g={sv[i][1]/(mu+1e-9):.3f}) | ig0={si[i][1]:.5f}(g={si[i][1]/(mu+1e-9):.3f}, dph={(si[i][2]-su[i][2]+180)%360-180:+6.1f})")

print("\n=== Check if VelLim=0.02 on PURE 375Hz@0.25 or 400Hz@0.25 (single tone!) gives g=0.375! ===")
SR = 48000.0; N = 8192
def fade_in(n, L=2048): return 1.0 if n >= L else 0.5*(1-math.cos(math.pi*n/L))
for f in (250.0, 300.0, 350.0, 375.0, 400.0, 450.0, 500.0):
    x3 = [fade_in(n)*0.25*math.sin(2*math.pi*f*n/SR) for n in range(N)]
    z2 = array.array("f", [0.0]*N)
    inp = oracle.interleave([array.array("f", x3), z2, z2, z2])
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="off", block_size=256), 4)[0]
    y1 = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs_base), 4)[0]
    y2 = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs_base+[("LSM", P0+9, 0.02)]), 4)[0]
    y3 = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs_base+[("LSM", P0+23, 0.0)]), 4)[0]
    ru = math.sqrt(sum(yu[i]**2 for i in range(24*256, 28*256)))
    g1 = math.sqrt(sum(y1[i]**2 for i in range(24*256, 28*256))) / ru
    g2 = math.sqrt(sum(y2[i]**2 for i in range(24*256, 28*256))) / ru
    g3 = math.sqrt(sum(y3[i]**2 for i in range(24*256, 28*256))) / ru
    print(f"  f={f:5.1f}Hz@0.25: def={g1:.5f}  vlim0.02={g2:.5f}  IgnLo=0:{g3:.5f}")

print("\n=== WAIT A SECOND! Check b=10..26 on system_sounds with IgnLo=0! Why was g=0.2123 < 0.2818?! ===")
for b in range(10, 26):
    s0 = b * 256
    ru = math.sqrt(sum(unlim[i]**2 for i in range(s0, s0+256))/256)
    rd = math.sqrt(sum(r_def[i]**2 for i in range(s0, s0+256))/256)
    rv = math.sqrt(sum(r_v02[i]**2 for i in range(s0, s0+256))/256)
    ri = math.sqrt(sum(r_ig0[i]**2 for i in range(s0, s0+256))/256)
    print(f"  b{b:2d}: u={ru:.4f} | def={rd/(ru+1e-9):.4f} | v02={rv/(ru+1e-9):.4f} | ig0={ri/(ru+1e-9):.4f}")
