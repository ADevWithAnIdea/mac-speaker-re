import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f2hex(x):
    return hex(struct.unpack("<I", struct.pack("<f", x))[0])

print("================ PART 1: HF sat_only os=0 de=0 ================")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
hf_in = oracle.interleave([chs_in[2], chs_in[3]])
box_hf = "ControlFreakHF"
ref_hf = oracle.run_box(box_hf, hf_in, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
pred_hf = Stage09ControlFreak.from_introspect(box_hf, enable_limiter=0, os_mode=0, deesser_strength=0.0).process_interleaved(hf_in, 2, 512)
print("  " + oracle.fmt_cmp("HF sat_only os=0 de=0", oracle.compare_f32(ref_hf, pred_hf)))

# Count differing blocks and inspect first 15 differing blocks!
n_blk = len(chs_in[2]) // 512
diff_blks = []
for b in range(n_blk):
    i0, i1 = b * 1024, (b + 1) * 1024
    nd = sum(1 for i in range(i0, i1) if ref_hf[i] != pred_hf[i])
    if nd > 0:
        max_e = max(abs(ref_hf[i] - pred_hf[i]) for i in range(i0, i1))
        pk = max(abs(hf_in[i]) for i in range(i0, i1))
        diff_blks.append((b, nd, max_e, pk))
print(f"  Differing blocks: {len(diff_blks)} / {n_blk}")
for b, nd, me, pk in diff_blks[:15]:
    # Estimate S_oracle and S_model in this block from largest sample using y = c1*x - c3*S^2*x^3
    i0, i1 = b * 1024, (b + 1) * 1024
    # pick largest |x|
    best_i = max(range(i0, i1), key=lambda i: abs(hf_in[i]))
    x = hf_in[best_i]
    yr, yp = ref_hf[best_i], pred_hf[best_i]
    print(f"    blk {b:4d}: nd={nd:4d} max_e={me:.3e} pk={pk:.5f} | best x={x:.6f} yr={yr:.9f} ({f2hex(yr)}) yp={yp:.9f} ({f2hex(yp)})")

print("\n================ PART 2: TP=1 solo impulse precision X-ray ================")
box_lf = "ControlFreakLF"
T_eff = struct.unpack("<f", struct.pack("<I", 0x3f7fffd9))[0] * (10.0 ** (-3.0 / 20.0))
print(f"  T_eff (f64) = {T_eff:.12f}, (f32) = {struct.unpack('<f', struct.pack('<f', T_eff))[0]:.12f} ({f2hex(T_eff)})")

# Test solo impulse at off=200 of block 2 (background 0.1 everywhere except impulse A at 2*512+200, and 0.0 around it for 20 samples so ONLY A enters the 12-tap TP FIR!)
for A in [0.75, 0.85, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]:
    N = 4 * 512
    L = [0.0] * N
    # Put 0.1 AFTER the impulse window (at 2*512+220..2*512+250) so hold=74 holds the impulse gain onto 0.1!
    # Wait: impulse at off=200 -> TP peak at off=205 (phase 1/8, tap 5 = 1.052304...) -> hold lasts 205..278 -> smoothed gain flat at 229..278!
    # So put probe amplitude 0.5 at off=225..245 (delayed by 24 -> output at 249..269, right in the flat plateau of g_sm = g_inst!)
    L[2*512 + 200] = A
    for k in range(225, 245):
        L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
    # Output at off=256 (delayed from 232, where input=0.5, and 256 is 51 samples after 205, well inside flat plateau 229..278, AND 256%16==0 where vDSP_conv sum(w_hs)==1.0 exact? Check!)
    g_vals = [out[2*(2*512 + o)] / 0.5 for o in range(250, 266)]
    g_min = min(g_vals)
    # Wait: compare against TP=0 with A_raw = A * h_tap!
    # Back-solve h_eff = (T_eff / g_min) / A
    h_eff = (T_eff / g_min) / A
    print(f"  A={A:5.2f}: g_min={g_min:.10f} ({f2hex(g_min)})  h_eff={h_eff:.10f} ({f2hex(h_eff)})")

print("\n================ PART 3: Inspect ALL 71 diffs of LF lim_only TP=1 ================")
lf_in = oracle.interleave([chs_in[0], chs_in[1]])
ref_tp1 = oracle.run_box(box_lf, lf_in, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
pred_tp1 = Stage09ControlFreak.from_introspect(box_lf, enable_sat=0, true_peak=1).process_interleaved(lf_in, 2, 512)
print("  " + oracle.fmt_cmp("LF lim_only TP=1", oracle.compare_f32(ref_tp1, pred_tp1)))
# Group diffs by frame
diff_frames = []
for f in range(len(chs_in[0])):
    rL, rR = ref_tp1[2*f], ref_tp1[2*f+1]
    pL, pR = pred_tp1[2*f], pred_tp1[2*f+1]
    if rL != pL or rR != pR:
        diff_frames.append(f)
# Cluster diff_frames
clusters = []
for f in diff_frames:
    if not clusters or f > clusters[-1][1] + 50:
        clusters.append([f, f, 1])
    else:
        clusters[-1][1] = f
        clusters[-1][2] += 1
print(f"  Diff frames: {len(diff_frames)} across {len(clusters)} clusters:")
for f0, f1, cnt in clusters:
    # compute max ratio diff
    errs = []
    for f in range(f0, f1+1):
        iL, iR = lf_in[2*(f-24)], lf_in[2*(f-24)+1]
        rL, pL = ref_tp1[2*f], pred_tp1[2*f]
        if rL != pL and abs(iL) > 1e-3:
            errs.append((f, rL/iL, pL/iL, (rL/iL) - (pL/iL)))
    if errs:
        dg = errs[len(errs)//2][3]
        print(f"    frames {f0}..{f1} (cnt={cnt:2d}, blk={f0//512}): mid_g_ref={errs[len(errs)//2][1]:.9f} mid_g_pred={errs[len(errs)//2][2]:.9f} dg={dg:+.3e}")
    else:
        print(f"    frames {f0}..{f1} (cnt={cnt:2d}, blk={f0//512})")
