import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000
N = 4096
P0 = 1034 * 1024  # ch0 prot_base = 1058816

params = oracle.get_box_params("AID37_general", "LSM")

def run_lsm(x0, ovs=None):
    z = array.array("f", [0.0] * len(x0))
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    out = oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs)
    return oracle.deinterleave(out, 4)[0]

def vel_ovs(extra=None, cr=0):
    ovs = [
        ("LSM", 1048587, float(cr)), # CompensateResonators
        ("LSM", 1048580, 0.0),       # ControlSamplePeak
        ("LSM", 1048581, 0.0),       # ControlDisplacement
        ("LSM", 1048582, 1.0),       # ControlVelocity
        ("LSM", 1048584, 0.0),       # ControlTemperature
        ("LSM", 1048601, 0.0),       # EnableAdaptiveRelease
    ]
    if extra:
        ovs.extend(extra)
    return ovs

def unlim_ovs(cr=0):
    return [
        ("LSM", 1048587, float(cr)),
        ("LSM", 1048580, 0.0),
        ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 0.0),
        ("LSM", 1048584, 0.0),
    ]

def proj_amp(sig, freq, s0, length):
    c = s = 0.0
    w = 2.0 * math.pi * freq / SR
    for i in range(s0, s0 + length):
        c += sig[i] * math.cos(w * i)
        s += sig[i] * math.sin(w * i)
    return 2.0 * math.hypot(c, s) / length

print("=== PART A: 187.5 Hz phi=0 amp sweep (FastRel=20ms, IgnLo=1 vs 0) ===")
for ign_lo in (1, 0):
    print(f"\n--- ch0 VelocityIgnoreLowBand = {ign_lo} ---")
    for amp in (0.30, 0.35, 0.50, 0.72, 0.73, 0.75, 1.00, 1.50):
        x0 = [amp * math.sin(2.0 * math.pi * 187.5 * n / SR) for n in range(N)]
        y_u = run_lsm(x0, unlim_ovs(0))
        y_v = run_lsm(x0, vel_ovs([("LSM", 1048577, 20.0), ("LSM", P0 + 23, float(ign_lo))], cr=0))
        gs = []
        for b in range(2, 14):
            s0 = b * 256
            gs.append(proj_amp(y_v, 187.5, s0, 256) / proj_amp(y_u, 187.5, s0, 256))
        print(f"amp={amp:4.2f}: " + " ".join(f"b{b}:{gs[b-2]:.5f}" for b in range(2, 8)) + f" | b12:{gs[10]:.5f}")

print("\n=== PART B: 150Hz (pure B0) + 600Hz (pure B2) UNSATURATED (a2=0.10, v_lim=0.0456) ===")
print(f"ch0 default VelocityLimit0={params[P0+9]['val']:.6f}, MaxVelAtten={params[P0+22]['val']:.2f} dB, IgnLo={params[P0+23]['val']}")
for ign_lo in (0, 1):
    for frel in (200.0, 10000.0):
        print(f"\n--- 150+600Hz IgnLo={ign_lo} FRel={frel} (a2=0.10) ---")
        for a0 in (0.0, 0.05, 0.10, 0.15, 0.25, 0.40, 0.70, 1.00):
            x0 = [a0 * math.sin(2*math.pi*150.0*n/SR) + 0.10 * math.sin(2*math.pi*600.0*n/SR) for n in range(N)]
            y_u = run_lsm(x0, unlim_ovs(0))
            y_v = run_lsm(x0, vel_ovs([("LSM", 1048577, frel), ("LSM", P0 + 23, float(ign_lo))], cr=0))
            g0_3 = proj_amp(y_v, 150.0, 3*256, 320) / proj_amp(y_u, 150.0, 3*256, 320) if a0 > 0 else 1.0
            g2_3 = proj_amp(y_v, 600.0, 3*256, 320) / proj_amp(y_u, 600.0, 3*256, 320)
            g0_12 = proj_amp(y_v, 150.0, 12*256, 320) / proj_amp(y_u, 150.0, 12*256, 320) if a0 > 0 else 1.0
            g2_12 = proj_amp(y_v, 600.0, 12*256, 320) / proj_amp(y_u, 600.0, 12*256, 320)
            print(f"  a0={a0:4.2f}: b3=(g0={g0_3:.5f}, g2={g2_3:.5f})  b12=(g0={g0_12:.5f}, g2={g2_12:.5f})")

print("\n=== PART C: VelOnly 521 Hz onset b0..b5 (CR=0 & CR=1, amp=0.1..0.8, start=0 vs 256 vs 512) ===")
for cr in (0, 1):
    print(f"\n--- 521 Hz CR={cr} (start=0) ---")
    for amp in (0.10, 0.20, 0.40, 0.80):
        x0 = [amp * math.sin(2*math.pi*521.0*n/SR) for n in range(N)]
        y_u = run_lsm(x0, unlim_ovs(cr))
        y_v = run_lsm(x0, vel_ovs([], cr=cr))
        # Our model prediction
        st = Stage10bLSMPdef.from_lsm_params(params, overrides=vel_ovs([], cr=cr))
        z = array.array("f", [0.0]*N)
        y_p = oracle.deinterleave(st.process_interleaved(oracle.interleave([array.array("f", x0), z, z, z]), 4, 256), 4)[0]
        # Compare gain on each block [160:256] (post-attack hold region)
        row = []
        for b in range(0, 6):
            s0 = b * 256 + 160
            # RMS ratio in hold region
            ru = math.sqrt(sum(y_u[i]**2 for i in range(s0, s0+96)))
            rv = math.sqrt(sum(y_v[i]**2 for i in range(s0, s0+96)))
            rp = math.sqrt(sum(y_p[i]**2 for i in range(s0, s0+96)))
            if ru > 1e-6:
                row.append(f"b{b}:O={rv/ru:.4f}/P={rp/ru:.4f}")
            else:
                row.append(f"b{b}:(0)")
        print(f"  amp={amp:.2f}: " + "  ".join(row))

print("\n=== PART D: Stress DispOnly CR=1 (100Hz@1.15 + 521Hz@0.35) b0..b18 ===")
N2 = 6144
x0 = [1.15*math.sin(2*math.pi*100.0*n/SR) + 0.35*math.sin(2*math.pi*521.0*n/SR) for n in range(N2)]
disp_ovs = [
    ("LSM", 1048587, 1.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 1.0),
    ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0),
]
y_u = run_lsm(x0, unlim_ovs(1))
y_d = run_lsm(x0, disp_ovs)
st = Stage10bLSMPdef.from_lsm_params(params, overrides=disp_ovs)
z = array.array("f", [0.0]*N2)
y_p = oracle.deinterleave(st.process_interleaved(oracle.interleave([array.array("f", x0), z, z, z]), 4, 256), 4)[0]
for b in range(0, 20):
    s0 = b * 256
    err = max(abs(y_d[i] - y_p[i]) for i in range(s0, s0+256))
    ru = math.sqrt(sum(y_u[i]**2 for i in range(s0, s0+256))/256)
    rd = math.sqrt(sum(y_d[i]**2 for i in range(s0, s0+256))/256)
    rp = math.sqrt(sum(y_p[i]**2 for i in range(s0, s0+256))/256)
    print(f"  b{b:2d}: max_err={err:.5f}  rms_O={rd:.5f}  rms_P={rp:.5f}  ratio_O={rd/(ru+1e-12):.4f}  ratio_P={rp/(ru+1e-12):.4f}")
