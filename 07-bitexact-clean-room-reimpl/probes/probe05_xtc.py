"""Probe 05: Black-box characterization & bit-exact (0 ULP) clean-room verification of 04_XTC (axtc).

Verifies all four investigation axes to literal 0 ULP (memcmp == 0):
  1. Steady-state FIR geometry: exact 2x2 symmetry (LL==RR, RL==LR to 0 ULP), 95-tap support (0..94),
     shift invariance across sh=0..512 (overlap-save history=128 -> spill at sh=384), and FIR-length
     sweep proving vDSP_DFT_zrop valid lengths {640, 768, 960, 1024} = f * 2^n.
  2. Identity convolver check (Mix=0%, Tukey=0.0): proves 64-byte aligned vDSP_DFT_zrop(640),
     hoff=512, roff=512-n, 1/2560 pre-scale, vDSP_zvmul(X, H), separate IFFTs + vDSP_vadd (0 ULP).
  3. Clean-room W -> 95-tap FIR synthesis from AID37 tuning plist (DspLibXTC_customFilterDictionary):
     delay_f=((float)d/sr)*sr, expf(o*logf(fc/f)), Mlp=1-1/(1+...), non-FMA M*W+(1-M), vDSP_zvmul(E,PH),
     Nyquist sign(i[511])*hypotf(r[511],i[511]), 64B-aligned vDSP_DFT_zrop(1024,INVERSE), Tukey window,
     and vDSP_sve DC preservation -> 0 ULP on both Stock AID37 (h_new) and AU-default (h_old).
  4. Full end-to-end real audio verification on system_sounds (613,134 frames = 1,226,268 floats)
     across block sizes bs=512, 256, 128, 64, 1024:
     - CF1 (0..4800) + CF2 (post-init BypassMode reset at ceil(4801/bs)*bs) via
       step=(1/sr)/(cf_ms/1000) (0x395a740d), sd=1-su, vDSP_vrampmul2(yB) + vDSP_vrampmuladd2(yA)
     - Steady state (10240..end)
     -> 0 / 1,226,268 diffs (max_ulp=0, max_abs=0.00e+00, memcmp == 0) across all block sizes.
"""

from __future__ import annotations

import array
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "stages"))

import oracle
from stage04_xtc import Stage04XTC


def make_impulse(n_frames: int, pos: int, ch: int = 0, amp: float = 1.0) -> array.array:
    buf = array.array("f", [0.0]) * (n_frames * 2)
    buf[pos * 2 + ch] = amp
    return buf


def probe_steady_state_and_geometry() -> None:
    print("=== 1. Steady-state FIR geometry, symmetry, and settling (bs=512) ===")
    N = 12288
    oL = oracle.run_box("XTC", make_impulse(N, 10240, 0), in_ch=2, block_size=512)
    oR = oracle.run_box("XTC", make_impulse(N, 10240, 1), in_ch=2, block_size=512)
    LL, RL = oracle.deinterleave(oL, 2)
    LR, RR = oracle.deinterleave(oR, 2)
    print(" ", oracle.fmt_cmp("LL vs RR", oracle.compare_f32(LL, RR)))
    print(" ", oracle.fmt_cmp("RL vs LR", oracle.compare_f32(RL, LR)))
    nz_big = [k for k in range(512) if abs(LL[10240 + k]) > 1e-6]
    nz_all = [k for k in range(512) if LL[10240 + k] != 0.0]
    print(f"  |h_LL| > 1e-6 lags: [{min(nz_big)}, {max(nz_big)}] (count={len(nz_big)}, 95 taps 0..94)")
    print(f"  non-zero lags:      [{min(nz_all)}, {max(nz_all)}] (count={len(nz_all)}, DFT block noise ~1e-9)")
    print(f"  DC sum(0..94):      h_LL={sum(LL[10240:10240+95]):.9f}, h_RL={sum(RL[10240:10240+95]):.9f}")

    print("\n=== 2. Shift invariance & overlap-save spill boundary (base=10240, bs=512) ===")
    for sh in [0, 1, 16, 128, 256, 383, 384, 512]:
        o = oracle.run_box("XTC", make_impulse(N, 10240 + sh, 0), in_ch=2, block_size=512)
        L, _ = oracle.deinterleave(o, 2)
        nz = [i for i in range(N) if L[i] != 0.0]
        if sh == 512:
            c = oracle.compare_f32(LL[10240:10240+512], L[10240+512:10240+1024])
            print(f"  sh={sh:3d}: abs_nz=[{min(nz)}, {max(nz)}] span={max(nz)-min(nz)+1:4d} | vs sh=0: {oracle.fmt_cmp('', c)}")
        else:
            print(f"  sh={sh:3d}: abs_nz=[{min(nz)}, {max(nz)}] span={max(nz)-min(nz)+1:4d} pre_nz={10240+sh-min(nz):3d}")

    print("\n=== 3. FIR length sweep -> vDSP_DFT_zrop valid length (f * 2^n) ===")
    for ms in [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0]:
        lo, hi = 0, 511
        while lo < hi:
            mid = (lo + hi) // 2
            o = oracle.run_box("XTC", make_impulse(N, 10240 + mid, 0), in_ch=2, block_size=512, overrides=[("XTC", 12, ms)])
            L, _ = oracle.deinterleave(o, 2)
            mx = max(i for i in range(N) if L[i] != 0.0)
            if mx > 10751:
                hi = mid
            else:
                lo = mid + 1
        hist = 512 - lo
        print(f"  FIR={ms:4.1f} ms ({int(round(ms*48)):3d} taps): first spill sh={lo:3d} -> history={hist:3d} -> N_dft = 512 + {hist} = {512+hist}")


def probe_identity_and_synthesis() -> Stage04XTC:
    print("\n=== 4. Bit-exact (0 ULP) Identity Convolver & W -> 95-tap Synthesis ===")
    stage = Stage04XTC.from_plan("AID37_general")

    # 4a. Identity convolver (Mix=0%, Tukey=0.0, GroupDelay=0%) in crossfade-free slice [193..511] of blk 29
    # (note: -p overrides cause periodic re-crossfades every 10 blocks; samples 193..511 of blk 29 are 100% steady-state)
    N_id = 32 * 512
    imp_id = make_impulse(N_id, 29 * 512 + 256, 0)
    ref_id = oracle.run_box(
        "XTC", imp_id, in_ch=2, block_size=512,
        overrides=[("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0)],
    )
    id_stage = Stage04XTC(
        stage.W11r, stage.W11i, stage.W12r, stage.W12i,
        params={**stage.params, 13: 0.0, 14: 0.0, 18: 0.0},
    )
    pred_id = id_stage.process_interleaved(imp_id, n_ch=2, block_size=512, startup_crossfade=False, post_init_second_crossfade=False)
    rL, rR = oracle.deinterleave(ref_id, 2)
    pL, pR = oracle.deinterleave(pred_id, 2)
    s0, s1 = 29 * 512 + 193, 30 * 512
    print(" ", oracle.fmt_cmp("Identity (Mix=0%,Tuk=0) L [193..511]", oracle.compare_f32(rL[s0:s1], pL[s0:s1])))
    print(" ", oracle.fmt_cmp("Identity (Mix=0%,Tuk=0) R [193..511]", oracle.compare_f32(rR[s0:s1], pR[s0:s1])))

    # 4b. Stock AID37 impulse response (512/512 frames = 0 ULP on both L and R)
    N = 12288
    imp_ss = make_impulse(N, 10240, 0)
    ref_ss = oracle.run_box("XTC", imp_ss, in_ch=2, block_size=512)
    pred_ss = stage.process_interleaved(imp_ss, n_ch=2, block_size=512, startup_crossfade=True, post_init_second_crossfade=True)
    rL, rR = oracle.deinterleave(ref_ss, 2)
    pL, pR = oracle.deinterleave(pred_ss, 2)
    print(" ", oracle.fmt_cmp("Stock AID37 impulse L [10240..10751]", oracle.compare_f32(rL[10240:10752], pL[10240:10752])))
    print(" ", oracle.fmt_cmp("Stock AID37 impulse R [10240..10751]", oracle.compare_f32(rR[10240:10752], pR[10240:10752])))

    # 4c. AU-default h_old synthesis (lp=10000/4, hp=900/2, tuk=1.0, gd=50% [d=47], mix=75%) in crossfade-free [193..511] of blk 29
    ref_old = oracle.run_box(
        "XTC", imp_id, in_ch=2, block_size=512,
        overrides=[
            ("XTC", 4, 10000.0), ("XTC", 5, 4.0), ("XTC", 6, 900.0), ("XTC", 7, 2.0),
            ("XTC", 13, 1.0), ("XTC", 14, 50.0), ("XTC", 18, 75.0), ("XTC", 20, 75.0),
        ],
    )
    old_stage = Stage04XTC(stage.W11r, stage.W11i, stage.W12r, stage.W12i, params={**stage.params, **stage.def_params})
    pred_old = old_stage.process_interleaved(imp_id, n_ch=2, block_size=512, startup_crossfade=False, post_init_second_crossfade=False)
    rL, rR = oracle.deinterleave(ref_old, 2)
    pL, pR = oracle.deinterleave(pred_old, 2)
    print(" ", oracle.fmt_cmp("AU-default h_old L [193..511]", oracle.compare_f32(rL[s0:s1], pL[s0:s1])))
    print(" ", oracle.fmt_cmp("AU-default h_old R [193..511]", oracle.compare_f32(rR[s0:s1], pR[s0:s1])))

    return stage


def probe_real_audio(stage: Stage04XTC) -> None:
    print("\n=== 5. Full end-to-end 0 ULP verification on system_sounds (0..end) ===")
    sys_path = oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "03_Tone1.f32"
    x_full = oracle.read_f32(sys_path)
    n_frames = len(x_full) // 2

    for bs in [512, 256, 128, 64, 1024]:
        y_ref = oracle.run_box("XTC", x_full, in_ch=2, block_size=bs)
        y_pred = stage.process_interleaved(x_full, n_ch=2, block_size=bs, startup_crossfade=True, post_init_second_crossfade=True)
        print(f"\n  --- system_sounds ({n_frames} frames, {len(x_full)} floats), block_size={bs} ---")
        slices = [
            ("FULL 0..end", 0, n_frames),
            ("CF1  0..5119", 0, 5120),
            ("CF2  5120..10239", 5120, 10240),
            ("SS   10240..end", 10240, n_frames),
        ]
        for label, s, e in slices:
            c = oracle.compare_f32(y_ref[s*2:e*2], y_pred[s*2:e*2])
            print(f"    {label:16s}: diffs={c['diffs']:7d}/{c['n']}  max_ulp={c['max_ulp']}  max_abs={c['max_abs']:.2e}  SNR={c['snr_db']:.2f} dB")


def main() -> None:
    probe_steady_state_and_geometry()
    stage = probe_identity_and_synthesis()
    probe_real_audio(stage)


if __name__ == "__main__":
    main()
