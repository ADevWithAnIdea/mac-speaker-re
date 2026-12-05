import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000

p_in = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/00_in.f32"
xin = oracle.read_f32(p_in)
y_stock = oracle.run_box("Norm", xin, block_size=512)

print("=== Testing reset mode (id=12) bitmask 0..15 and algo version (id=13) on system_sounds ===")
for rm in [0, 1, 2, 4, 5, 8, 9, 12, 13, 15]:
    y = oracle.run_box("Norm", xin, block_size=512, overrides=[("Norm", 12, float(rm))])
    c = oracle.compare_f32(y_stock, y)
    print(f"  resetMode={rm:2d} (bin={rm:04b}): {oracle.fmt_cmp('vs stock', c)}")

for av in [1, 2, 3, 4]:
    y = oracle.run_box("Norm", xin, block_size=512, overrides=[("Norm", 13, float(av))])
    c = oracle.compare_f32(y_stock, y)
    print(f"  algoVer={av}:             {oracle.fmt_cmp('vs stock', c)}")

for rq in [0, 1, 2, 3]:
    y = oracle.run_box("Norm", xin, block_size=512, overrides=[("Norm", 3, float(rq))])
    c = oracle.compare_f32(y_stock, y)
    print(f"  renderQual={rq}:          {oracle.fmt_cmp('vs stock', c)}")

for gc in [0, 1, 2]:
    y = oracle.run_box("Norm", xin, block_size=512, overrides=[("Norm", 32, float(gc))])
    c = oracle.compare_f32(y_stock, y)
    print(f"  gainCurve={gc}:           {oracle.fmt_cmp('vs stock', c)}")
