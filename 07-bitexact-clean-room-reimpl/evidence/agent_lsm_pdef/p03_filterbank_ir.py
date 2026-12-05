import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def get_ir(base_sig, t0, eps, ov, bs=512):
    N = len(base_sig) // 4
    r0 = oracle.run_box("LSM", base_sig, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off", overrides=ov)
    sig1 = array.array("f", base_sig)
    sig1[t0 * 4] += eps
    r1 = oracle.run_box("LSM", sig1, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off", overrides=ov)
    h = [(r1[i*4] - r0[i*4]) / eps for i in range(N)]
    return h, r0

def main():
    N = 8192
    # 1) Test PeakOnly with DC=2.0 on ch0 (flat gain = 0.5 across all bands!)
    dc = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        dc[i*4] = 2.0
    ov_pk = [
        ("LSM", 1048580, 1.0), # Peak=1
        ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0),
        ("LSM", 1048584, 0.0),
        ("LSM", 1048587, 0.0), # CompRes=0
    ]
    h_dc, r_dc = get_ir(dc, 4096, 1e-3, ov_pk)
    print("=== 1. PeakOnly with DC=2.0 ===")
    print("  steady output at 4096..4100:", [r_dc[i*4] for i in range(4096, 4100)])
    nz = [(i - 4096 - 352, h_dc[i]) for i in range(N) if abs(h_dc[i]) > 1e-6]
    print(f"  IR non-zero count: {len(nz)}, span relative to t0+352: [{nz[0][0]} .. {nz[-1][0]}]")
    for k, v in nz[:10]:
        print(f"    lag={k:4d}: {v:+.8f}")

    # 2) Test VelOnly with 521 Hz @ 0.8, MaxVelocityAttenuation = 6.020599913 dB (ch0 pid 1058838)
    tone = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        tone[i*4] = 0.8 * math.sin(2*math.pi*521*i/48000)
    ov_vel = [
        ("LSM", 1048580, 0.0),
        ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 1.0), # Vel=1
        ("LSM", 1048583, 0.0),
        ("LSM", 1048584, 0.0),
        ("LSM", 1048587, 0.0), # CompRes=0
        ("LSM", 1058838, 6.0205999), # ch0 MaxVelocityAttenuation = 6.0206 dB -> g = 0.5
    ]
    h0, r0 = get_ir(tone, 4096, 1e-3, ov_vel)
    nz0 = [(i - 4096 - 352, h0[i]) for i in range(N) if abs(h0[i]) > 1e-5]
    print(f"\n=== 2. VelOnly (521Hz, MaxAtt=6.02dB) IR at t0=4096 ===")
    print(f"  IR non-zero (>1e-5) count: {len(nz0)}, span rel to t0+352: [{nz0[0][0]} .. {nz0[-1][0]}]")
    nz_any = [(i - 4096 - 352, h0[i]) for i in range(N) if abs(h0[i]) > 1e-7]
    print(f"  IR non-zero (>1e-7) span rel to t0+352: [{nz_any[0][0]} .. {nz_any[-1][0]}], total_len={nz_any[-1][0]-nz_any[0][0]+1}")
    print(f"  h[0] (at t0+352) = {h0[4096+352]:.8f}")
    # Check symmetry around lag 0!
    sym_err = max(abs(h0[4096+352+k] - h0[4096+352-k]) for k in range(1, 256))
    print(f"  Symmetry error max|h[+k]-h[-k]| for k=1..255: {sym_err:.3e}")

    # Check phase invariance across shifts p = 1, 2, 4, 8, 16, 32, 64, 128, 256!
    print("\n=== 3. Shift invariance of VelOnly IR (relative to t0=4096) ===")
    for p in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        hp, _ = get_ir(tone, 4096 + p, 1e-3, ov_vel)
        max_d = max(abs(hp[4096+p+352+k] - h0[4096+352+k]) for k in range(-300, 300))
        # Find exact span of hp
        sp = [i - (4096 + p + 352) for i in range(N) if abs(hp[i]) > 1e-6]
        print(f"  shift p={p:3d}: max_diff={max_d:.6e}, span=[{sp[0]:+4d} .. {sp[-1]:+4d}] (len={sp[-1]-sp[0]+1})")

    # 4) Also check what FilterbankLatency parameter does!
    print("\n=== 4. FilterbankLatency parameter (pid 1048597, default=2.0 ms = 96 samp) ===")
    for fbl in (1.0, 2.0, 3.0, 4.0):
        ov_f = ov_vel + [("LSM", 1048597, fbl)]
        hf, _ = get_ir(tone, 4096, 1e-3, ov_f)
        sp = [i - (4096 + 352) for i in range(N) if abs(hf[i]) > 1e-6]
        print(f"  FilterbankLatency={fbl} ms: span=[{sp[0]:+4d} .. {sp[-1]:+4d}] (len={sp[-1]-sp[0]+1}), h[0]={hf[4096+352]:.6f}")

if __name__ == "__main__":
    main()
