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

def ts_hx_mag(f, rdc, bl, mms_g, rms, kms, fs=48000.0):
    mms = mms_g * 1e-3
    g0 = bl / (rdc * mms)
    d1 = (rms + bl * bl / rdc) / mms
    w0_sq = kms / mms
    K = 2.0 * fs; K2 = K * K
    a0 = K2 + d1 * K + w0_sq
    b0 = g0 / a0; b1 = 2*b0; b2 = b0
    a1 = (2.0 * (w0_sq - K2)) / a0
    a2 = (K2 - d1 * K + w0_sq) / a0
    w = 2.0 * math.pi * f / fs
    num = complex(b0 + b1*math.cos(w) + b2*math.cos(2*w), -b1*math.sin(w) - b2*math.sin(2*w))
    den = complex(1.0 + a1*math.cos(w) + a2*math.cos(2*w), -a1*math.sin(w) - a2*math.sin(2*w))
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
    rdc = pval(12289); bl = pval(12292); mms = pval(12293); rms = pval(12294); kms = pval(12295)
    vfs = pval(1058816); vlim0 = pval(1058825); xlim = pval(1058818)
    fs = 48000.0

    ov_vel = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058838, 36.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ]

    print("=== 1. Move Kms in bank hi=12 (pid 12295) so f0 = 675 Hz (between 600 & 750) ===")
    kms_675 = (2.0 * math.pi * 675.0) ** 2 * (mms * 1e-3)
    ov_675 = ov_vel + [("LSM", 12295, kms_675)]
    for f in (450, 525, 600, 650, 675, 700, 750, 900):
        hv = ts_hv_mag(f, rdc, bl, mms, rms, kms_675, fs)
        a_pk = vlim0 / (vfs * hv)
        a_on = find_onset(f, ov_675, a_pk)
        print(f"  f={f:4d} Hz (f0=675): A_onset/A_pk = {a_on/a_pk:.6f}")

    print("\n=== 2. Check Rdc=8.0 in bank hi=12 (pid 12289) & R_par=0 & Vlim0*2 at 600 Hz ===")
    for name, extra, rdc_u, vl_u in [
        ("default (Rdc=4.211)", [], rdc, vlim0),
        ("Rdc=8.0 (pid 12289)", [("LSM", 12289, 8.0)], 8.0, vlim0),
        ("Rpar=0.0 (pid 1058817)", [("LSM", 1058817, 0.0)], rdc, vlim0),
        ("Vlim0*2", [("LSM", 1058825, vlim0*2)], rdc, vlim0*2),
        ("Rms*5 (damped Q!)", [("LSM", 12294, rms*5)], rdc, vlim0),
    ]:
        rms_u = rms*5 if "Rms*5" in name else rms
        hv = ts_hv_mag(600.0, rdc_u, bl, mms, rms_u, kms, fs)
        a_pk = vl_u / (vfs * hv)
        a_on = find_onset(600.0, ov_vel + extra, a_pk)
        print(f"  {name:24s} @ 600Hz: A_onset/A_pk = {a_on/a_pk:.6f}")

    print("\n=== 3. Check ControlDisplacement (DispOnly) onset ratio at 150, 300, 450, 521, 600 Hz ===")
    ov_dsp = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 1.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ]
    for f in (150, 300, 450, 521, 600):
        hx = ts_hx_mag(f, rdc, bl, mms, rms, kms, fs)
        a_pk = xlim / (vfs * hx)
        a_on = find_onset(f, ov_dsp, a_pk)
        print(f"  DispOnly f={f:4d} Hz: A_onset/A_pk = {a_on/a_pk:.6f}")

if __name__ == "__main__":
    main()
