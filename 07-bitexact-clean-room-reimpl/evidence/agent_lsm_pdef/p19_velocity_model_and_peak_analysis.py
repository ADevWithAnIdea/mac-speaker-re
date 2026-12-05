import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def ts_hv_mag(f, rdc, bl, mms_g, rms, kms, fs=48000.0):
    mms = mms_g * 1e-3
    g0 = bl / (rdc * mms)
    d1 = (rms + bl * bl / rdc) / mms
    w0_sq = kms / mms
    K = 2.0 * fs; K2 = K * K
    a0 = K2 + d1 * K + w0_sq
    b0 = (g0 * K) / a0; b2 = -b0
    a1 = (2.0 * (w0_sq - K2)) / a0
    a2 = (K2 - d1 * K + w0_sq) / a0
    w = 2.0 * math.pi * f / fs
    num = complex(b0 + b2 * math.cos(2*w), -b2 * math.sin(2*w))
    den = complex(1.0 + a1 * math.cos(w) + a2 * math.cos(2*w), -a1 * math.sin(w) - a2 * math.sin(2*w))
    return abs(num / den)

def find_onset(f, ov, a_est, N=4096):
    fs = 48000.0
    lo, hi = 0.5 * a_est, 1.3 * a_est
    r0_ov = [("LSM", 1048587, 0.0)]
    for _ in range(15):
        mid = 0.5 * (lo + hi)
        x = array.array("f", [0.0] * (N * 4))
        for i in range(N):
            x[i*4] = mid * min(1.0, i / 512.0) * math.sin(2*math.pi*f*i/fs)
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov)
        r0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=r0_ov)
        if oracle.compare_f32(r0, r)["exact"]:
            lo = mid
        else:
            hi = mid
    return hi

def main():
    params = oracle.get_box_params("AID37_general", "LSM")
    def pval(pid): return float(params[pid].get("val", params[pid].get("cur")))
    rdc = pval(15361); bl = pval(15364); mms = pval(15365); rms = pval(15366); kms = pval(15367)
    vfs = pval(1058816); vlim0 = pval(1058825)
    fs = 48000.0

    ov_vel = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058838, 36.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ]

    print("=== 1. Move Kms so f0 = 700 Hz (kms_new = (2*pi*700)^2 * mms) -> does 0.979 bump move? ===")
    kms_new = (2.0 * math.pi * 700.0) ** 2 * (mms * 1e-3)
    ov_kms = ov_vel + [("LSM", 15367, kms_new)]
    for f in (450, 525, 600, 675, 700, 725, 800):
        hv = ts_hv_mag(f, rdc, bl, mms, rms, kms_new, fs)
        a_pk = vlim0 / (vfs * hv)
        a_on = find_onset(f, ov_kms, a_pk)
        print(f"  f={f:4d} Hz (f0=700): A_onset/A_pk = {a_on/a_pk:.6f}")

    print("\n=== 2. Check PilotToneAmplitude_dB, FilterbankLatency, AttackTime, LookAhead on PeakOnly impulse (amp=2.0) ===")
    Ni = 4096
    ximp = array.array("f", [0.0] * (Ni * 4))
    ximp[2048 * 4] = 2.0
    ov_pk = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048590, 0.0),
    ]
    for name, extra in [
        ("default (Pilot=-36, FB=2, Att=3.33, LA=0.67)", []),
        ("Pilot=-60 dB", [("LSM", 1026, -60.0)]),
        ("Pilot=-20 dB", [("LSM", 1026, -20.0)]),
        ("FB=1.0 ms", [("LSM", 1048597, 1.0)]),
        ("FB=4.0 ms", [("LSM", 1048597, 4.0)]),
        ("Att=2.0 ms", [("LSM", 1048593, 2.0)]),
        ("LA=0.0 ms", [("LSM", 1048592, 0.0)]),
        ("LA=1.333 ms", [("LSM", 1048592, 1.3333333)]),
    ]:
        r = oracle.run_box("LSM", ximp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk + extra)
        pk_idx = 2048 + 352
        print(f"  {name:46s}: out[pk]={r[pk_idx*4]:.8f}, out[pk+1]={r[(pk_idx+1)*4]:+.8f}")

    print("\n=== 3. Check PilotToneAmplitude_dB & LookAhead & FilterbankLatency on VelOnly 600 Hz onset ===")
    hv600 = ts_hv_mag(600.0, rdc, bl, mms, rms, kms, fs)
    a_pk = vlim0 / (vfs * hv600)
    for name, extra in [
        ("default", []),
        ("Pilot=-60 dB", [("LSM", 1026, -60.0)]),
        ("Pilot=-20 dB", [("LSM", 1026, -20.0)]),
        ("FB=1.0 ms", [("LSM", 1048597, 1.0)]),
        ("FB=4.0 ms", [("LSM", 1048597, 4.0)]),
        ("LA=0.0 ms", [("LSM", 1048592, 0.0)]),
        ("LA=1.333 ms", [("LSM", 1048592, 1.3333333)]),
        ("Att=2.0 ms", [("LSM", 1048593, 2.0)]),
        ("UseStaticModel=1", [("LSM", 15383, 1.0)]),
    ]:
        a_on = find_onset(600.0, ov_vel + extra, a_pk)
        print(f"  {name:24s}: A_onset/A_pk = {a_on/a_pk:.6f}")

if __name__ == "__main__":
    main()
