import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
dc = 1.0 / 65536.0

# Compare pred vs oracle block-by-block on 1 kHz 0 dBFS onset (bs=64 and bs=512)
n = 4096
x = array.array("f", [0.0]) * (2 * n)
for i in range(n):
    x[2*i] = math.sin(2.0 * math.pi * 1000.0 * i / SR)
    x[2*i+1] = dc

for bs in [64, 512]:
    ref = oracle.run_box("Norm", x, 2, block_size=bs)
    pred = Stage01Norm.from_introspect("Norm").process_interleaved(x, 2, bs)
    print(f"\n=== 1 kHz 0 dBFS onset bs={bs} ===")
    for b in range(min(12, n // bs)):
        idx = b * bs + bs - 1
        if idx < 144: continue
        gr = ref[2*idx+1] / dc
        gp = pred[2*idx+1] / dc
        print(f"  b={b:2d} (end={(b+1)*bs:4d}): ref_g={gr:.7f} ({20*math.log10(gr):+.4f}dB) | pred_g={gp:.7f} ({20*math.log10(gp):+.4f}dB) | diff_dB={20*math.log10(gp/gr):+.4f}")
