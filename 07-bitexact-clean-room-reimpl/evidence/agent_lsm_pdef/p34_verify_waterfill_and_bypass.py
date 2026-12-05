import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def ts_hv_filter(x, rdc, bl, mms_g, rms, kms, vfs, fs=48000.0):
    mms = mms_g * 1e-3
    g0 = bl / (rdc * mms)
    d1 = (rms + bl * bl / rdc) / mms
    w0_sq = kms / mms
    K = 2.0 * fs; K2 = K * K
    a0 = K2 + d1 * K + w0_sq
    b0 = (g0 * K) / a0; b2 = -b0
    a1 = (2.0 * (w0_sq - K2)) / a0
    a2 = (K2 - d1 * K + w0_sq) / a0
    z1 = z2 = 0.0
    out = []
    for s in x:
        v = s * vfs
        y = b0 * v + z1
        z1 = -a1 * y + z2
        z2 = b2 * v - a2 * y
        out.append(y)
    return out

def main():
    params = oracle.get_box_params("AID37_general", "LSM")
    def pval(pid): return float(params[pid].get("val", params[pid].get("cur")))
    rdc = pval(12289); bl = pval(12292); mms = pval(12293); rms = pval(12294); kms = pval(12295)
    vfs = pval(1058816); vlim0 = pval(1058825)
    fs = 48000.0

    print("=== 1. Inspect system_sounds_v100_Pdef around first diff (frame 2560) ===")
    in_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32")
    out_pdef = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "10_LSM.f32")
    out_poff = oracle.run_box("LSM", in_sys[:8192*4], in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off")

    # Compute predicted velocity v(t) on resonator-compensated signal (= out_poff shifted back by 352!)
    u0 = [out_poff[(i+352)*4] for i in range(8192 - 352)]
    v0 = ts_hv_filter(u0, rdc, bl, mms, rms, kms, vfs, fs)
    print(f"  ch0 Vlim0 = {vlim0:.6f} m/s")
    for blk in range(0, 24):
        s = blk * 256
        e = min(s + 256, len(v0))
        vmax = max(abs(x) for x in v0[s:e])
        # Count diffs in output block [s..e] on ch0!
        diffs = sum(1 for i in range(s, e) if out_pdef[i*4] != out_poff[i*4])
        maxd = max(abs(out_pdef[i*4] - out_poff[i*4]) for i in range(s, e))
        # Also check ch0 max|out_poff|
        umax = max(abs(out_poff[i*4]) for i in range(s, e))
        print(f"  blk {blk:2d} [{s:4d}..{e-1:4d}]: max|v_in|={vmax:.6f} ({vmax/vlim0:5.2f}x) | out_diffs={diffs:3d}, max|diff|={maxd:.3e}, max|out|={umax:.4f}")

    print("\n=== 2. Check Band 0 ignored (150 Hz) + 521 Hz on ch0 (does Band 0 eat velocity headroom?) ===")
    ov_vel = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058838, 36.0), ("LSM", 1058839, 1.0), ("LSM", 1058840, 1.0),
    ]
    N = 16384
    for a150 in (0.0, 0.05, 0.10, 0.15):
        x = array.array("f", [0.0] * (N * 4))
        for i in range(N):
            x[i*4] = 0.2 * math.sin(2*math.pi*521*i/fs) + a150 * math.sin(2*math.pi*150*i/fs)
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
        re = sum(r[i*4] * math.cos(2*math.pi*521*i/fs) for i in range(10000, 14000)) * 2 / 4000
        im = sum(r[i*4] * math.sin(2*math.pi*521*i/fs) for i in range(10000, 14000)) * 2 / 4000
        re0 = sum(r[i*4] * math.cos(2*math.pi*150*i/fs) for i in range(10000, 14000)) * 2 / 4000
        im0 = sum(r[i*4] * math.sin(2*math.pi*150*i/fs) for i in range(10000, 14000)) * 2 / 4000
        print(f"  a150={a150:.2f}: out_521={math.hypot(re,im):.6f}, out_150={math.hypot(re0,im0):.6f}")

    print("\n=== 3. Check VelOnly 600 Hz vs 521 Hz right above onset (why 0.950 vs 0.979?) ===")
    # Check what steady-state g is at 1.00, 1.05, 1.10, 1.20, 1.50, 2.00 * A_pk for 521 Hz AND 600 Hz!
    for f in (521.0, 600.0):
        # Compute analytical A_pk
        mms_kg = mms * 1e-3; g0 = bl / (rdc * mms_kg); d1 = (rms + bl*bl/rdc)/mms_kg; w0_sq = kms/mms_kg
        K = 2*fs; K2 = K*K; a0 = K2 + d1*K + w0_sq; b0 = g0*K/a0; a1 = 2*(w0_sq-K2)/a0; a2 = (K2-d1*K+w0_sq)/a0
        w = 2*math.pi*f/fs
        hv = abs(complex(b0 - b0*math.cos(2*w), b0*math.sin(2*w)) / complex(1 + a1*math.cos(w) + a2*math.cos(2*w), -a1*math.sin(w) - a2*math.sin(2*w)))
        a_pk = vlim0 / (vfs * hv)
        print(f"  --- f = {f} Hz (A_pk = {a_pk:.6f}) ---")
        for mult in (0.94, 0.96, 0.98, 1.00, 1.05, 1.20, 2.00):
            x = array.array("f", [0.0] * (8192 * 4))
            for i in range(8192):
                env = 0.5*(1 - math.cos(math.pi*i/2048)) if i < 2048 else 1.0
                x[i*4] = (a_pk * mult) * env * math.sin(2*math.pi*f*i/fs)
            r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off",
                               overrides=ov_vel + [("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0)])
            re = sum(r[(i+352)*4] * math.cos(2*math.pi*f*i/fs) for i in range(4096, 7296)) * 2 / 3200
            im = sum(r[(i+352)*4] * math.sin(2*math.pi*f*i/fs) for i in range(4096, 7296)) * 2 / 3200
            out_a = math.hypot(re, im)
            print(f"    mult={mult:4.2f}: g={out_a/(a_pk*mult):.6f}, out_a/A_pk={out_a/a_pk:.6f}")

if __name__ == "__main__":
    main()
