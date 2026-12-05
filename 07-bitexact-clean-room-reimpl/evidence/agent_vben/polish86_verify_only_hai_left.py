import array
import math
import sys
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage02_virtbass import Stage02VirtBass


def snr_db(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    e = np.sum((a - b) ** 2)
    return float("inf") if e == 0 else 10.0 * math.log10(np.sum(b ** 2) / e)


def main():
    params = oracle.get_box_params("AID37_general", "VirtBass")
    tracks = [
        ("system_sounds", 96000),
        ("speech",        96000),
        ("music_synth",   96000),
        ("bass_sines",    144000),
        ("stepped_pink",  96000),
        ("dynamic_probe", 96000),
    ]
    print("=== Compare Mon=2 vs Mon=3(ALC=0) vs Mon=3(ALC=1) vs DryLow(with AP_8k) on all 6 tracks (bs=512) ===")
    for name, nfr in tracks:
        x = oracle.read_f32(oracle.CAPTURES_DIR / f"{name}_v100_Poff" / "01_Norm.f32")[: nfr * 2]
        res = {}
        for label, ov in [
            ("Mon2",       {1: 2.0}),
            ("Mon3_ALC0",  {0: 0.0, 1: 3.0}),
            ("Mon3_ALC1",  {0: 1.0, 1: 3.0}),
            ("Mon1_Stock", {}),
        ]:
            ov_l = [("VirtBass", k, v) for k, v in ov.items()]
            ref = oracle.run_box("VirtBass", x, block_size=512, overrides=ov_l)
            st = Stage02VirtBass.from_virtbass_params(params, overrides=ov)
            pred = st.process_interleaved(x, block_size=512)
            res[label] = snr_db(pred, ref)
        # Also isolate DryLow (LR8_LP -> AP_8k -> H_AI) by subtracting exact Dry HP+AP (p7=-100, p8=-100 -> wait: p8=-100 removes dry low!)
        ref_dryfull = oracle.run_box("VirtBass", x, block_size=512, overrides=[("VirtBass", 0, 0.0), ("VirtBass", 7, -100.0)])
        ref_dryhp   = oracle.run_box("VirtBass", x, block_size=512, overrides=[("VirtBass", 0, 0.0), ("VirtBass", 7, -100.0), ("VirtBass", 8, -100.0)])
        st_df = Stage02VirtBass.from_virtbass_params(params, overrides={0: 0.0, 7: -100.0})
        st_dh = Stage02VirtBass.from_virtbass_params(params, overrides={0: 0.0, 7: -100.0, 8: -100.0})
        pred_df = st_df.process_interleaved(x, block_size=512)
        pred_dh = st_dh.process_interleaved(x, block_size=512)
        dl_ref = np.asarray(ref_dryfull, dtype=np.float64) - np.asarray(ref_dryhp, dtype=np.float64)
        dl_pred = np.asarray(pred_df, dtype=np.float64) - np.asarray(pred_dh, dtype=np.float64)
        snr_dl = snr_db(dl_pred, dl_ref)
        print(
            f"  {name:14s}: Mon2={res['Mon2']:6.2f} | DryLow(AP8k)={snr_dl:6.2f} | "
            f"Mon3(ALC=0)={res['Mon3_ALC0']:6.2f} | Mon3(ALC=1)={res['Mon3_ALC1']:6.2f} | Mon1_Stock={res['Mon1_Stock']:6.2f} dB"
        )


if __name__ == "__main__":
    main()
