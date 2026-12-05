import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
cap_path = oracle.CAPTURES_DIR / "music_synth_v100_Pdef" / "09_ControlFreak.f32"
x = oracle.read_f32(cap_path)
ref = oracle.deinterleave(oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off"), 4)
st = Stage10bLSMPdef.from_lsm_params(params)
pred = oracle.deinterleave(st.process_interleaved(x, 4, 512), 4)
unlim = oracle.deinterleave(oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off"), 4)

# Compare ch0 ref vs pred in 256-sample blocks where error is largest
n_blk = len(ref[0]) // 256
errs = []
over = under = 0.0
for b in range(n_blk):
    s0 = b * 256
    e = sum((ref[0][i] - pred[0][i])**2 for i in range(s0, s0+256))
    ru = math.sqrt(sum(unlim[0][i]**2 for i in range(s0, s0+256))/256)
    rr = math.sqrt(sum(ref[0][i]**2 for i in range(s0, s0+256))/256)
    rp = math.sqrt(sum(pred[0][i]**2 for i in range(s0, s0+256))/256)
    if rp < rr: over += e
    else: under += e
    errs.append((e, b, ru, rr, rp))

tot = over + under + 1e-30
print(f"music_synth_v100 ch0 (log-linear +14.3): SNR={oracle.compare_f32(ref[0], pred[0])['snr_db']:.2f} dB | over-cut={100*over/tot:.1f}%, under-cut={100*under/tot:.1f}%")
errs.sort(reverse=True)
for e, b, ru, rr, rp in errs[:10]:
    print(f"  b={b:4d} (t={b*256/48000:5.2f}s): err_rms={math.sqrt(e/256):.5f}  u={ru:.4f}  gO={rr/(ru+1e-9):.3f}  gP={rp/(ru+1e-9):.3f}")
