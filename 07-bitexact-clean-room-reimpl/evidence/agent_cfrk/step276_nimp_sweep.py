import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
box = "ControlFreakHF"
ov = [(box, 1, 1), (box, 14, 0), (box, 16, 1), (box, 10, 0), (box, 17, 40.0), (box, 19, 0.0)]

for n_imp in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 24, 25, 32, 64]:
    x = array.array("f", [0.0] * (2 * 256))
    for k in range(n_imp):
        x[2 * (100 + k)] = 0.2 * math.sin(1.7 * (k + 1)) + 0.1 * math.cos(2.9 * (k + 1))
    y1 = [f2u(v) for v in oracle.run_box(box, x, 2, block_size=1, overrides=ov)[0::2]]
    y4 = [f2u(v) for v in oracle.run_box(box, x, 2, block_size=4, overrides=ov)[0::2]]
    y8 = [f2u(v) for v in oracle.run_box(box, x, 2, block_size=8, overrides=ov)[0::2]]
    y16 = [f2u(v) for v in oracle.run_box(box, x, 2, block_size=16, overrides=ov)[0::2]]
    d4 = [i for i in range(256) if y4[i] != y1[i]]
    d8 = [i for i in range(256) if y8[i] != y4[i]]
    d16 = [i for i in range(256) if y16[i] != y1[i]]
    print(f"n_imp={n_imp:2d}: bs4_vs_1={len(d4):3d} {str(d4[:5]):25s} | bs8_vs_4={len(d8):2d} | bs16_vs_1={len(d16):3d} {str(d16[:5])}")
