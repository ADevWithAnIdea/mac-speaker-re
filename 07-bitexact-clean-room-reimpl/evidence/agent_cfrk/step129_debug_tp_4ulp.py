import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

box_lf = "ControlFreakLF"
N = 4 * 512

print("=== 1. Check if TP filter has ANY nonzero tap outside m=0..11 (test m=-6..-1 and m=12..18)! ===")
def get_out(wd):
    L = [0.0] * N
    for idx, val in wd.items(): L[2*512 + idx] = val
    for k in range(230, 250): L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
    return out[2*(2*512 + 256)]

base18 = {200: 1.0, 199: 0.25}
o_base18 = get_out(base18)
print(f"base18 out = {o_base18:.10f} ({hex(f2u(o_base18))})")
for m in [-6, -5, -4, -3, -2, -1, 0, 11, 12, 13, 14, 15, 16]:
    wd = dict(base18)
    idx = 205 - m
    wd[idx] = 0.5
    o_p = get_out(wd)
    wd[idx] = -0.5
    o_m = get_out(wd)
    if o_p != o_base18 or o_m != o_base18:
        print(f"  p18 m={m:+3d} (idx={idx}): NONZERO! o(+0.5)={hex(f2u(o_p))} o(-0.5)={hex(f2u(o_m))} diff_u=({f2u(o_p)-f2u(o_base18):+d}, {f2u(o_m)-f2u(o_base18):+d})")
    else:
        print(f"  p18 m={m:+3d} (idx={idx}): exact ZERO")

base38 = {200: 1.0, 199: 0.75}
o_base38 = get_out(base38)
print(f"\nbase38 out = {o_base38:.10f} ({hex(f2u(o_base38))})")
for m in [-4, -3, -2, -1, 0, 11, 12, 13, 14, 15]:
    wd = dict(base38)
    idx = 205 - m
    wd[idx] = 0.5
    o_p = get_out(wd)
    wd[idx] = -0.5
    o_m = get_out(wd)
    if o_p != o_base38 or o_m != o_base38:
        print(f"  p38 m={m:+3d} (idx={idx}): NONZERO! diff_u=({f2u(o_p)-f2u(o_base38):+d}, {f2u(o_m)-f2u(o_base38):+d})")
    else:
        print(f"  p38 m={m:+3d} (idx={idx}): exact ZERO")

print("\n=== 2. Check our step127 tp_batch_p18 worst residuals ===")
p18_ols = [-0.0089850111, +0.0161201051, -0.0288048585, +0.0515317079,
           -0.1107271057, +1.0523042679, +0.1486492019, -0.0643485932,
           +0.0359400729, -0.0212733259, +0.0118919288, +0.0018498895]
T_eff = u2f(0x3f353bd4)
data = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin").read_bytes()
errs = []
for t in range(150):
    vals = struct.unpack("<12ff", data[t*52:(t+1)*52])
    x, o_ref = vals[:12], vals[12]
    pk_pred = abs(sum(p18_ols[m] * x[m] for m in range(12)))
    g_pred = T_eff / pk_pred
    o_pred = 0.5 * g_pred
    errs.append((abs(o_pred - o_ref), t, o_ref, o_pred, pk_pred, x))
errs.sort(reverse=True)
for e, t, orf, opr, pkp, x in errs[:10]:
    # Run exact Stage09ControlFreak(TP=0) with pk_pred to check vDSP_conv w_hs!
    L = [0.0] * N
    L[2*512 + 205] = f32(pkp)
    for k in range(230, 250): L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    o0 = Stage09ControlFreak.from_introspect(box_lf, enable_sat=0, true_peak=0).process_interleaved(sig, 2, 512)[2*(2*512+256)]
    du = f2u(o0) - f2u(orf)
    print(f"  t={t:3d}: o_ref={orf:.9f} ({hex(f2u(orf))})  o_tp0(pkp)={o0:.9f} ({hex(f2u(o0))})  du={du:+d} | pk_pred={pkp:.8f} | x[0],x[11]=({x[0]:+.3f},{x[11]:+.3f})")
