"""Step 16: Inspect i=0..20 and i=380..400 of ramp, AND nail exact eps + smoother + cubic to 0 ULP."""
import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

ov = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]
xs = [0.001 * k for k in range(-1000, 1001, 5)]
sig = array.array("f", [0.0] * (len(xs) * 2))
for i, x in enumerate(xs):
    sig[i*2] = x; sig[i*2+1] = x
ref = oracle.run_box("ControlFreakLF", sig, in_ch=2, block_size=len(xs), overrides=ov)
ref512 = oracle.run_box("ControlFreakLF", sig, in_ch=2, block_size=512, overrides=ov)
print("bs=401 vs bs=512:", oracle.fmt_cmp("401v512", oracle.compare_f32(ref, ref512)))

c1 = f32(1.0117267370223999)
c3 = f32((4.0/27.0) * (c1**3))
print("Check i=0..15 and i=385..400 (bs=401):")
for i in list(range(16)) + list(range(385, 401)):
    x = xs[i]
    pred = f32(c1*x - c3*x**3)
    print(f"  i={i:3d} x={x:+7.3f}: ref={ref[i*2]:+12.9f} pred={pred:+12.9f} diff={ref[i*2]-pred:+.3e}")
