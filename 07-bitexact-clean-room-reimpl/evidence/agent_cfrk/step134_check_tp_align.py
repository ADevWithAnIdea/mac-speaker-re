import array, ctypes, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

box_lf = "ControlFreakLF"
N = 4 * 512

data = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin").read_bytes()
x37 = list(struct.unpack("<12ff", data[37*52:38*52])[:12])

print("=== Test 1: Shift x37 by d=0..31 (peak_pos=205..236), read fixed plateau at 288 (288%16==0) ===")
# Put probe 0.5 at 255..275 (delayed output at 279..299 -> 288 is in plateau [229+d..278+d] for d=10..31; wait: for d=0..31, hold=74 so 205+74=279! Use probe 0.5 at 248..258 -> delayed at 272..282! Wait: for d=31, peak_pos=236 -> flat plateau starts at 236+24=260, ends at 236+74=310! For d=0, peak_pos=205 -> flat plateau is 229..278! Overlap of ALL d=0..31 is 260..278 -> pick 272!)
o_vals = []
m_vals = []
for d in range(32):
    L = [0.0] * N
    for m in range(12): L[2*512 + 205 + d - m] = x37[m]
    for k in range(245, 255): L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out_o = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
    out_m = Stage09ControlFreak.from_introspect(box_lf, enable_sat=0, true_peak=1).process_interleaved(sig, 2, 512)
    vo = out_o[2*(2*512 + 272)]
    vm = out_m[2*(2*512 + 272)]
    o_vals.append(f2u(vo))
    m_vals.append(f2u(vm))
    print(f"  d={d:2d} (pos={205+d:3d}, pos%16={(205+d)%16:2d}): oracle={hex(f2u(vo))}  model={hex(f2u(vm))}  diff_u={f2u(vm)-f2u(vo):+d}")

print("\n=== Test 2: Block size sweep bs=1,2,3,4,5,6,7,8,12,16,32 on x37 (peak_pos=205) ===")
L = [0.0] * N
for m in range(12): L[2*512 + 205 - m] = x37[m]
for k in range(245, 255): L[2*512 + k] = 0.5
sig = oracle.interleave([array.array("f", L), array.array("f", L)])
for bs in [1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 32, 64, 512]:
    out_o = oracle.run_box(box_lf, sig, 2, block_size=bs, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
    out_m = Stage09ControlFreak.from_introspect(box_lf, enable_sat=0, true_peak=1).process_interleaved(sig, 2, bs)
    vo = out_o[2*(2*512 + 272)]
    vm = out_m[2*(2*512 + 272)]
    print(f"  bs={bs:3d}: oracle={hex(f2u(vo))}  model={hex(f2u(vm))}  diff_u={f2u(vm)-f2u(vo):+d}")
