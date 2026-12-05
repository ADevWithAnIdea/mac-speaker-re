import array, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
SCRATCH = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk"
with open(f"{SCRATCH}/tp_loud_in.f32", "rb") as f:
    x = array.array("f"); x.frombytes(f.read())
x = x[:200]

box = "ControlFreakLF"
ov1 = [(box, 14, 1), (box, 16, 0), (box, 6, 1)]
r1 = oracle.run_box(box, x, 2, block_size=1, overrides=ov1)
r4 = oracle.run_box(box, x, 2, block_size=4, overrides=ov1)
r16 = oracle.run_box(box, x, 2, block_size=16, overrides=ov1)

y1 = Stage09ControlFreak.from_introspect(box, enable_sat=False, enable_limiter=True, true_peak=True).process_interleaved(x, 2, 1)
y4 = Stage09ControlFreak.from_introspect(box, enable_sat=False, enable_limiter=True, true_peak=True).process_interleaved(x, 2, 4)
y16 = Stage09ControlFreak.from_introspect(box, enable_sat=False, enable_limiter=True, true_peak=True).process_interleaved(x, 2, 16)

print("fr | r4-r1  y4-y1 | r16-r1 y16-y1 | y1-r1  y16-r16")
for fr in range(25, 55):
    i = 2 * fr
    dr4 = f2u(r4[i]) - f2u(r1[i]); dy4 = f2u(y4[i]) - f2u(y1[i])
    dr16 = f2u(r16[i]) - f2u(r1[i]); dy16 = f2u(y16[i]) - f2u(y1[i])
    e1 = f2u(y1[i]) - f2u(r1[i]); e16 = f2u(y16[i]) - f2u(r16[i])
    if any([dr4, dy4, e1, e16]):
        print(f"{fr:2d} | {dr4:+5d}  {dy4:+5d} | {dr16:+6d} {dy16:+6d} | {e1:+5d}  {e16:+7d}")
