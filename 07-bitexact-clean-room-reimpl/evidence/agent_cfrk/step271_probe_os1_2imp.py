import array, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
box = "ControlFreakHF"

def run_test(name, vals, flav=0, offset=100):
    ov = [(box, 1, 1), (box, 14, 0), (box, 16, 1), (box, 10, flav), (box, 17, 40.0), (box, 19, 0.0)]
    x = array.array("f", [0.0] * (2 * 256))
    for k, v in enumerate(vals):
        x[2 * (offset + k)] = v
    outs = {}
    for bs in [1, 2, 3, 4, 8, 15, 16, 256]:
        y = oracle.run_box(box, x, 2, block_size=bs, overrides=ov)
        outs[bs] = [f2u(y[2 * i]) for i in range(256)]
    print(f"=== {name} (offset={offset}) ===")
    for bs in [2, 3, 4, 8, 15, 16, 256]:
        diffs = [i for i in range(256) if outs[bs][i] != outs[1][i]]
        d4 = sum(1 for i in range(256) if outs[bs][i] != outs[4][i])
        d16 = sum(1 for i in range(256) if outs[bs][i] != outs[16][i])
        fstr = f"n={len(diffs)} [{diffs[0]}..{diffs[-1]}]" if diffs else "EXACT"
        print(f"  bs={bs:3d}: vs bs1={fstr:24s} | vs bs4={d4:3d} | vs bs16={d16:3d}")

run_test("1-imp flav=0", [1.0], flav=0, offset=100)
run_test("2-imp flav=0", [1.0, 0.5], flav=0, offset=100)
run_test("4-imp flav=0", [1.0, 0.5, -0.75, 0.25], flav=0, offset=100)
run_test("1-imp A=1.5 flav=1", [1.5], flav=1, offset=100)
run_test("1-imp flav=0 offset=0", [1.0], flav=0, offset=0)
