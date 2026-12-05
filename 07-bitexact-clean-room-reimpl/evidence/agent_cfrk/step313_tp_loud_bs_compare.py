import array, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def ulp(a, b):
    ua, ub = f2u(a), f2u(b)
    ia = (0x80000000 - ua) if (ua & 0x80000000) else ua
    ib = (0x80000000 - ub) if (ub & 0x80000000) else ub
    return ia - ib

SCRATCH = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk"
with open(f"{SCRATCH}/tp_loud_in.f32", "rb") as f:
    x_ld = array.array("f"); x_ld.frombytes(f.read())
x_ld = x_ld[:2048]  # 1024 frames

box = "ControlFreakLF"
ov = [(box, 14, 1), (box, 16, 0), (box, 6, 1)]
r = {}
y = {}
for bs in [1, 4, 16]:
    r[bs] = oracle.run_box(box, x_ld, 2, block_size=bs, overrides=ov)
    y[bs] = Stage09ControlFreak.from_introspect(box, enable_sat=False, enable_limiter=True, true_peak=True).process_interleaved(x_ld, 2, bs)
    c = oracle.compare_f32(r[bs], y[bs])
    print(f"bs={bs:2d}: " + oracle.fmt_cmp("ours vs oracle", c))

# Check bs4-bs1 and bs16-bs1 correlation between ours and oracle!
for b2 in [4, 16]:
    rd = [ulp(r[b2][i], r[1][i]) for i in range(len(x_ld))]
    yd = [ulp(y[b2][i], y[1][i]) for i in range(len(x_ld))]
    tot_r = sum(1 for v in rd if v != 0)
    tot_y = sum(1 for v in yd if v != 0)
    same = sum(1 for a, b in zip(rd, yd) if a != 0 and a == b)
    same_sgn = sum(1 for a, b in zip(rd, yd) if a != 0 and b != 0 and (a>0)==(b>0))
    print(f"bs{b2}-bs1: oracle={tot_r}, ours={tot_y}, exact_match={same}/{tot_r}, same_sign={same_sgn}/{tot_r}")

# Print first 10 diffs at bs=1 (where vDSP_conv is pure scalar dotpr!)
print("\nFirst 12 diffs at bs=1:")
cnt = 0
for i in range(0, len(x_ld), 2):
    u0 = ulp(y[1][i], r[1][i])
    if u0 != 0:
        print(f"  fr={i//2:4d}: ref={r[1][i]:+.8f} ours={y[1][i]:+.8f} ulp={u0:+d}")
        cnt += 1
        if cnt >= 12: break
