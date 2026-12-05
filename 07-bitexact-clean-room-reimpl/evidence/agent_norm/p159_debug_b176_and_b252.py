import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0
x = array.array("f"); x.frombytes((oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "00_in.f32").read_bytes())
ref = array.array("f"); ref.frombytes((oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32").read_bytes())

# Compute p512 (unweighted proxy, close enough to see where silence vs sound is!) for b = 0..220
nblk = (len(x)//2) // 512
p512 = []
for b in range(250):
    s0 = b*512
    p = sum(x[2*i]**2 + x[2*i+1]**2 for i in range(s0, s0+512)) / 512.0
    p512.append(p)

print("=== system_sounds 512-block power profile b=60..210 ===")
for k in range(12, 28):
    b = k * 8
    # Check boxcar with delay=26, win=75: indices [b-26-75 .. b-26) = [b-101 .. b-26)
    # Also check delay=0, delay=8, delay=16, delay=26!
    def box_db(d, w):
        s = sum(p512[i] for i in range(max(0, b-d-w), max(0, b-d))) / w
        return 10.0*math.log10(max(s, 1e-18)) - 0.691
    Lb_now = 10.0*math.log10(max(sum(p512[b-8:b])/8.0, 1e-18)) - 0.691
    print(f"  k={k:2d} (b={b:3d}): now8={Lb_now:6.1f} | d26w75={box_db(26,75):6.1f}  d26w64={box_db(26,64):6.1f}  d16w75={box_db(16,75):6.1f}  d0w75={box_db(0,75):6.1f}")
