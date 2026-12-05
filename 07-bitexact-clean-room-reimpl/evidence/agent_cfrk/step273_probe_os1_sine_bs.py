import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
box = "ControlFreakHF"

for flav in [0, 1]:
    ov = [(box, 1, 1), (box, 14, 0), (box, 16, 1), (box, 10, flav), (box, 17, 40.0), (box, 19, 0.0)]
    x = array.array("f", [0.0] * (2 * 512))
    for i in range(512):
        # broadband mix of sines so all taps are active and non-zero
        v = 0.2 * math.sin(2*math.pi*1000.0*i/48000.0) + 0.15 * math.sin(2*math.pi*7321.0*i/48000.0) + 0.1 * math.cos(2*math.pi*15111.0*i/48000.0)
        x[2*i] = v
        x[2*i+1] = v * 0.7
    outs = {}
    for bs in [1, 2, 3, 4, 7, 8, 15, 16, 32, 64, 512]:
        y = oracle.run_box(box, x, 2, block_size=bs, overrides=ov)
        outs[bs] = [f2u(y[2*i]) for i in range(512)]
    print(f"=== broadband flav={flav} ===")
    for bs in [2, 3, 4, 7, 8, 15, 16, 32, 64, 512]:
        d1 = sum(1 for i in range(512) if outs[bs][i] != outs[1][i])
        d4 = sum(1 for i in range(512) if outs[bs][i] != outs[4][i])
        d16 = sum(1 for i in range(512) if outs[bs][i] != outs[16][i])
        print(f"  bs={bs:3d}: vs bs1={d1:3d} | vs bs4={d4:3d} | vs bs16={d16:3d}")
