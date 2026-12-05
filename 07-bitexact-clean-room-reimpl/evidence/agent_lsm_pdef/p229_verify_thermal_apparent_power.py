import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef, _build_admittance_iir

SR = 48000.0
ps = oracle.get_box_params("AID37_general", "LSM")
ov_tmp = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0),
]

# Test Tweeter at 4000, 12000, 16000 Hz! (4000 Hz has |Y|/Re=1.001, 16000 Hz has |Y|/Re=1.0615!)
print("=== 1. Tweeter b_hard at 4kHz, 12kHz, 16kHz (distinguishes |Y| vs Re(Y)!) ===")
Nt = int(2.0 * SR)
for f in (4000.0, 12000.0, 16000.0):
    x = array.array("f", [0.0] * (Nt * 4))
    for i in range(Nt): x[i*4 + 2] = 0.25 * math.sin(2.0 * math.pi * f * i / SR)
    yu = oracle.deinterleave(oracle.run_box("LSM", x, in_ch=4, block_size=256, protection="off", overrides=[("LSM", 1048587, 0.0)]), 4)[2]
    yo = oracle.deinterleave(oracle.run_box("LSM", x, in_ch=4, block_size=256, protection="default", overrides=ov_tmp), 4)[2]
    st = Stage10bLSMPdef.from_lsm_params(ps, overrides=ov_tmp)
    ym = oracle.deinterleave(st.process_interleaved(x, in_ch=4, block_size=256), 4)[2]
    def fb(sig):
        for b in range(5, Nt//256):
            i0, i1 = b*256, (b+1)*256
            if math.sqrt(sum(sig[k]**2 for k in range(i0,i1))/max(sum(yu[k]**2 for k in range(i0,i1)),1e-12)) < 0.90: return b
        return -1
    print(f"  Tweeter f={f:7.1f}Hz: Oracle b_hard={fb(yo):3d}  Ours(Re(V*I*))={fb(ym):3d}")

# Test Woofer with 2-tone (100 Hz + 10000 Hz, equal Vrms) to distinguish:
#   (A) V_rms * I_rms = sqrt(mean(v^2) * mean(i^2)) -> P = sqrt(0.5+0.5) * sqrt(0.5*Y1^2 + 0.5*Y2^2) = 0.2149 * V^2
#   (B) sum_k P(f_k) = 0.5*V^2*(|Y1| + |Y2|) = 0.2097 * V^2
#   (C) Re(V * I*) = 0.5*V^2*(Re(Y1) + Re(Y2)) = 0.1826 * V^2
#   (D) I_rms^2 * R_dc -> 0.5*V^2*(|Y1|^2 + |Y2|^2)*R_dc = 0.1795 * V^2
#   (E) I_rms^2 * R_eff(w) or mean(|v*i|)
# Even better: check Woofer 10000 Hz with bank6 Le = 300 uH (HUGE inductance! |Y| >> Re(Y)!)
print("\n=== 2. Woofer 5000 Hz with HUGE Le=300uH (Re(Y) << |Y|!) ===")
# At 5kHz, Le=300uH -> w*Le = 9.42 Ohms, Rdc = 3.89 -> |Z| = 10.2, Re(Z) = 4.1 ->
#   |Y| = 0.0980, Re(Y) = 0.0394 (2.5x DIFFERENCE!!)
Nt2 = int(3.0 * SR)
x2 = array.array("f", [0.0] * (Nt2 * 4))
for i in range(Nt2): x2[i*4 + 0] = 0.85 * math.sin(2.0 * math.pi * 5000.0 * i / SR)
for le_u in (62.0, 150.0, 300.0):
    ovs = list(ov_tmp) + [("LSM", 6144 + 16, le_u * 1e-6), ("LSM", 6144 + 17, 0.0)]
    yu = oracle.deinterleave(oracle.run_box("LSM", x2, in_ch=4, block_size=256, protection="off", overrides=[("LSM", 1048587, 0.0)]), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", x2, in_ch=4, block_size=256, protection="default", overrides=ovs), 4)[0]
    bh = -1
    for b in range(5, Nt2//256):
        i0, i1 = b*256, (b+1)*256
        if math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/max(sum(yu[k]**2 for k in range(i0,i1)),1e-12)) < 0.90:
            bh = b; break
    print(f"  Woofer 5kHz Le={le_u:5.1f}uH (Le2=0): Oracle b_hard = {bh}")

# Check Woofer 1kHz@0.85 (0..700 blocks) around 2nd hard cut (b=590..635) AND Tweeter around 2nd hard cut (b=385..405)!
print("\n=== 3. Exact 2nd hard cut timing: Woofer b=590..630 & Tweeter b=385..405 ===")
Nt_wf = int(4.0 * SR)
xtw = array.array("f", [0.0] * (Nt_wf * 4))
for i in range(Nt_wf): xtw[i*4 + 0] = 0.85 * math.sin(2.0 * math.pi * 1000.0 * i / SR)
yu_w = oracle.deinterleave(oracle.run_box("LSM", xtw, in_ch=4, block_size=512, protection="off", overrides=[("LSM", 1048587, 0.0)]), 4)[0]
yo_w = oracle.deinterleave(oracle.run_box("LSM", xtw, in_ch=4, block_size=512, protection="default", overrides=ov_tmp), 4)[0]
st_w = Stage10bLSMPdef.from_lsm_params(ps, overrides=ov_tmp)
ym_w = oracle.deinterleave(st_w.process_interleaved(xtw, in_ch=4, block_size=512), 4)[0]
print("Woofer b=595..628:")
for b in range(595, 628):
    i0, i1 = b*256, (b+1)*256
    ru = math.sqrt(sum(yu_w[k]**2 for k in range(i0,i1))/256)
    go = math.sqrt(sum(yo_w[k]**2 for k in range(i0,i1))/256)/ru
    gm = math.sqrt(sum(ym_w[k]**2 for k in range(i0,i1))/256)/ru
    if b in (595, 598, 599, 600, 601, 602, 603, 604, 610, 614, 615, 616, 618, 620, 625):
        print(f"  b={b:3d}: g_or={go:.5f}  g_my={gm:.5f}")
