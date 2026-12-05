import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
params = oracle.get_box_params("AID37_general", "LSM")
ov_tmp = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0),
]

def trace_temp(label, x, ch_probe):
    N = len(x) // 4
    yo = oracle.deinterleave(oracle.run_box("LSM", x, in_ch=4, block_size=512, protection="default", overrides=ov_tmp), 4)[ch_probe]
    yu = oracle.deinterleave(oracle.run_box("LSM", x, in_ch=4, block_size=512, protection="off", overrides=[("LSM", 1048587, 0.0)]), 4)[ch_probe]
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_tmp)
    ym = oracle.deinterleave(st.process_interleaved(x, in_ch=4, block_size=512), 4)[ch_probe]
    n_blk = N // 256
    # Find top 10 worst blocks and key transitions!
    errs = []
    go_arr = []; gm_arr = []
    for b in range(n_blk):
        i0, i1 = b*256, (b+1)*256
        ru = math.sqrt(sum(yu[k]**2 for k in range(i0, i1))/256)
        ro = math.sqrt(sum(yo[k]**2 for k in range(i0, i1))/256)
        rm = math.sqrt(sum(ym[k]**2 for k in range(i0, i1))/256)
        ep = sum((yo[k] - ym[k])**2 for k in range(i0, i1))
        go = ro / max(ru, 1e-12); gm = rm / max(ru, 1e-12)
        go_arr.append(go); gm_arr.append(gm)
        errs.append((ep, b, go, gm, max(abs(yo[k]-ym[k]) for k in range(i0, i1))))
    tot_ep = sum(e[0] for e in errs)
    tot_sp = sum(yo[k]**2 for k in range(N))
    print(f"\n=== {label} (SNR = {10*math.log10(tot_sp/max(tot_ep,1e-30)):.2f} dB) ===")
    # Find first block where g < 0.999 (soft onset) and first block where g < 0.90 (hard onset)
    o_soft = next((b for b, g in enumerate(go_arr) if g < 0.999 and b > 5), -1)
    m_soft = next((b for b, g in enumerate(gm_arr) if g < 0.999 and b > 5), -1)
    o_hard = next((b for b, g in enumerate(go_arr) if g < 0.90 and b > 5), -1)
    m_hard = next((b for b, g in enumerate(gm_arr) if g < 0.90 and b > 5), -1)
    print(f"  Soft onset (g<0.999): Oracle b={o_soft}, Ours b={m_soft} (delta={m_soft-o_soft:+d})")
    print(f"  Hard onset (g<0.900): Oracle b={o_hard}, Ours b={m_hard} (delta={m_hard-o_hard:+d})")
    errs_sorted = sorted(errs, reverse=True)
    print("  Top 8 worst blocks:")
    for ep, b, go, gm, ma in errs_sorted[:8]:
        print(f"    blk={b:4d}: share={100*ep/tot_ep:5.1f}%  g_or={go:.5f}  g_my={gm:.5f}  diff={gm-go:+.5f}  max_abs={ma:.4f}")
    # Print window around hard onset!
    print(f"  Around hard onset (b={o_hard-5}..{o_hard+10}):")
    for b in range(max(0, o_hard-5), min(n_blk, o_hard+11)):
        print(f"    b={b:4d}: g_or={go_arr[b]:.5f}  g_my={gm_arr[b]:.5f}  diff={gm_arr[b]-go_arr[b]:+.5f}")
    # Print coarse trajectory every 40 blocks
    print("  Coarse trajectory:")
    for b in range(o_soft - 5, n_blk, 60):
        if b < 0: continue
        print(f"    b={b:4d}: g_or={go_arr[b]:.5f}  g_my={gm_arr[b]:.5f}  diff={gm_arr[b]-go_arr[b]:+.5f}")

# 1. Tweeter 4kHz@0.25 (3s + 3s)
Nt_tw = int(6.0 * SR)
xtt = array.array("f", [0.0] * (Nt_tw * 4))
for i in range(Nt_tw):
    xtt[i*4 + 0] = 0.01 * math.sin(2.0 * math.pi * 1000.0 * i / SR)
    xtt[i*4 + 2] = (0.25 if i < int(3.0 * SR) else 0.01) * math.sin(2.0 * math.pi * 4000.0 * i / SR)
trace_temp("TempOnly tweeter 4kHz@0.25 (3s+3s)", xtt, 2)

# 2. Woofer 1kHz@0.85 (6s + 2s)
Nt_wf = int(8.0 * SR)
xtw = array.array("f", [0.0] * (Nt_wf * 4))
for i in range(Nt_wf):
    xtw[i*4 + 0] = (0.85 if i < int(6.0 * SR) else 0.05) * math.sin(2.0 * math.pi * 1000.0 * i / SR)
    xtw[i*4 + 2] = 0.01 * math.sin(2.0 * math.pi * 4000.0 * i / SR)
trace_temp("TempOnly woofer 1kHz@0.85 (6s+2s)", xtw, 0)

# 3. Also test Woofer at 3 frequencies (200 Hz, 521 Hz, 1000 Hz, 3000 Hz) to check Y(z) accuracy vs RC timing!
print("\n=== 3. Woofer hard-onset block across frequencies (200, 521, 1000, 2500 Hz) ===")
Nt_f = int(3.0 * SR)
for freq, amp in [(200.0, 0.85), (521.0, 0.85), (1000.0, 0.85), (2500.0, 0.85)]:
    xf = array.array("f", [0.0] * (Nt_f * 4))
    for i in range(Nt_f):
        xf[i*4 + 0] = amp * math.sin(2.0 * math.pi * freq * i / SR)
    yo = oracle.deinterleave(oracle.run_box("LSM", xf, in_ch=4, block_size=512, protection="default", overrides=ov_tmp), 4)[0]
    yu = oracle.deinterleave(oracle.run_box("LSM", xf, in_ch=4, block_size=512, protection="off", overrides=[("LSM", 1048587, 0.0)]), 4)[0]
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_tmp)
    ym = oracle.deinterleave(st.process_interleaved(xf, in_ch=4, block_size=512), 4)[0]
    def first_drop(sig, thr):
        for b in range(5, Nt_f//256):
            i0, i1 = b*256, (b+1)*256
            g = math.sqrt(sum(sig[k]**2 for k in range(i0,i1)) / max(sum(yu[k]**2 for k in range(i0,i1)), 1e-12))
            if g < thr: return b
        return -1
    print(f"  f={freq:6.1f}Hz: soft(0.995) O={first_drop(yo,0.995):3d} M={first_drop(ym,0.995):3d} | hard(0.90) O={first_drop(yo,0.90):3d} M={first_drop(ym,0.90):3d}")
