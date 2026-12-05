import sys, array, struct, math
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

c1 = u2f(0x3f818043)
c3 = u2f(0x3e1d1a80)
xc = 2.96504
f_clip = xc * (c1 - c3 * xc * xc)
print(f"c1={c1:.9f} c3={c3:.9f} f_clip={f_clip:.9f}")

box = "ControlFreakHF"
for max_sat in [0.0, 12.0]:
    # First measure S on a single impulse of amp A with de=0!
    for A in [0.1, 1.0, 10.0, 100.0]:
        x = array.array("f", [0.0]*(2*512))
        x[2*100] = A
        ov0 = [(box, 1, 0), (box, 14, 0), (box, 16, 1), (box, 10, 1), (box, 17, max_sat), (box, 19, 0.0)]
        y0 = oracle.run_box(box, x, 2, block_size=512, overrides=ov0)
        ov12 = [(box, 1, 0), (box, 14, 0), (box, 16, 1), (box, 10, 1), (box, 17, max_sat), (box, 19, 12.0)]
        y12 = oracle.run_box(box, x, 2, block_size=512, overrides=ov12)
        v0 = y0[2*100]
        vals = [y12[2*(100+k)] for k in range(8)]
        print(f"max_sat={max_sat:4.1f} A={A:5.1f}: y0[100]={v0:.8f} | y12[100..105]={[round(v,7) for v in vals[:6]]}")
        if A >= 10.0:
            # At A>=10 with max_sat=12, wait: S is scaled by min(1, 10^(max_sat/20)/blk_pk)!
            # So S_eff = S_det * min(1, max_sat_lin / A)!
            # Check ratio y12[100] / y0[100]!
            print(f"   ratio y12[100]/y0[100] = {vals[0]/v0:.9f}")
