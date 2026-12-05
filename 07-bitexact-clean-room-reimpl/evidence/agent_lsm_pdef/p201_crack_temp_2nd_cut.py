import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
params = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(params)
cc2 = st0.cfg_c.ch[2]

# Tweeter is ch2 (spkr_type = vals[21504+2] = 1 -> therm_base = 18432 + 1024 = 19456, prot_base = 1036*1024 = 1060864)
spkr2 = int(round(params[21504 + 2]["val"]))
T2 = 18432 + spkr2 * 1024  # therm_base for tweeter
P2 = 1036 * 1024           # prot_base for ch2
print(f"Tw ch2: spkr_type={spkr2} T2={T2} P2={P2}")
print(f"  T_amb={cc2.ambient_c:.2f} T_soft={cc2.temp_soft_limit:.2f} T_hard={cc2.temp_hard_limit:.2f} T_head={cc2.temp_headroom:.2f} MaxAtt={cc2.max_temp_atten_db:.2f} dB")
print(f"  Rth_vc={cc2.rth_vc:.3f} tau_vc={cc2.tau_vc:.3f}s Rth_mag={cc2.rth_mag:.3f} tau_mag={cc2.tau_mag:.3f}s")

# 5.0 seconds heat (937 blocks) + 2.0 seconds cool (375 blocks) = 1312 blocks = 335872 samples
N_HEAT = 900 * 256
N_COOL = 300 * 256
N = N_HEAT + N_COOL

def run_temp_1node(amp=0.25, extra=None):
    # Drive ch2 with 4kHz@amp for N_HEAT, then tiny 4kHz@0.005 probe during N_COOL so we read exact gain during cooldown!
    x2 = array.array("f", [0.0]*N)
    w = 2.0 * math.pi * 4000.0 / SR
    for n in range(N_HEAT):
        x2[n] = amp * math.sin(w * n)
    for n in range(N_HEAT, N):
        x2[n] = 0.005 * math.sin(w * n)
    z = array.array("f", [0.0]*N)
    inp = oracle.interleave([z, z, x2, z])
    ovs = [
        ("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 0.0), ("LSM", 1048584, 1.0),
        ("LSM", T2 + 5, 0.0),  # MagnetThermalResistance = 0 -> PURE 1-NODE MODEL!
    ]
    if extra: ovs.extend(extra)
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[2]
    # Compute block-by-block gain g[b] = rms(yo) / rms(x2_delayed)
    # Note: 4kHz has period 12 samples -> rms over 256 samples is exact amp/sqrt(2) (ignore block 0..2 delay)
    gs = []
    for b in range(N // 256):
        s0 = b * 256
        a_ref = amp if b < (N_HEAT // 256) else 0.005
        ry = math.sqrt(sum(yo[i]*yo[i] for i in range(s0, s0+256)) / 256.0)
        gs.append(ry / (a_ref / math.sqrt(2.0)))
    return gs

def analyze_cuts(label, gs):
    # Find sharp drops (g[b] - g[b-1] < -0.02) in heat region b=10..890
    drops = []
    for b in range(10, 890):
        if gs[b] - gs[b-1] < -0.015:
            # group consecutive blocks of same drop
            if not drops or b > drops[-1][1] + 5:
                drops.append([b, b, gs[b-1], gs[b]])
            else:
                drops[-1][1] = b
                drops[-1][3] = gs[b]
    # Find first soft-zone cut (g < 0.995)
    b_soft = next((b for b in range(10, 890) if gs[b] < 0.995), -1)
    # Measure cooldown rate from b=910 to b=1150!
    g910, g1000, g1100, g1180 = gs[910], gs[1000], gs[1100], gs[1180]
    d_str = ", ".join(f"b{d[0]}..{d[1]}:{d[2]:.4f}->{d[3]:.4f}" for d in drops)
    print(f"{label:26s}: soft@b{b_soft:3d} | drops=[{d_str}] | g890={gs[890]:.4f} | cool: 910={g910:.4f} 1000={g1000:.4f} 1100={g1100:.4f} 1180={g1180:.4f}")

print("\n=== 1-NODE (Rth_mag=0) SWEEP ON TWEETER 4kHz@0.25 ===")
gs_base = run_temp_1node(0.25)
analyze_cuts("BASE (1-node, amp=0.25)", gs_base)

# Sweep TemperatureHeadroom (P2+26, default ~10)
for th in (0.0, 2.0, 5.0, 10.0, 20.0):
    analyze_cuts(f"Headroom={th:4.1f}", run_temp_1node(0.25, [("LSM", P2+26, th)]))

# Sweep MaxTemperatureAttenuation (P2+25, default 12)
for ma in (6.0, 12.0, 18.0, 24.0):
    analyze_cuts(f"MaxTempAtt={ma:4.1f}", run_temp_1node(0.25, [("LSM", P2+25, ma)]))

# Sweep SlowReleaseTime (1048578, default 100000 ms)
for sr_ms in (5000.0, 20000.0, 100000.0, 500000.0):
    analyze_cuts(f"SlowRel={sr_ms:7.0f}ms", run_temp_1node(0.25, [("LSM", 1048578, sr_ms)]))

# Sweep T_soft (P2+4) with T_hard fixed!
for ts in (60.0, 80.0, 95.0, 105.0, 115.0):
    analyze_cuts(f"T_soft={ts:5.1f} (Th={cc2.temp_hard_limit:.0f})", run_temp_1node(0.25, [("LSM", P2+4, ts)]))

# Sweep amp!
for amp in (0.20, 0.22, 0.25, 0.30, 0.40):
    analyze_cuts(f"amp={amp:.2f}", run_temp_1node(amp))

# Sweep tau_vc (T2+4)!
for tv in (1.0, 2.0, 2.79, 5.0):
    analyze_cuts(f"tau_vc={tv:.2f}s", run_temp_1node(0.25, [("LSM", T2+4, tv)]))

# Sweep TemperatureResponseRateFactor (1048603)!
for trrf in (0.0, 1.0, 5.0):
    analyze_cuts(f"TempRateFactor={trrf:.1f}", run_temp_1node(0.25, [("LSM", 1048603, trrf)]))
