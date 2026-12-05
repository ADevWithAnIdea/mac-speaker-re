import sys, math, struct, plistlib
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
rdc = params[12289]["val"]; bl = params[12292]["val"]; mms = params[12293]["val"]*1e-3
rms_m = params[12294]["val"]; kms = params[12295]["val"]; vfs = params[1058816]["val"]
g0 = bl/(rdc*mms); d1 = (rms_m + bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*fs; a0 = K*K + d1*K + w0_sq
a1 = 2.0*(w0_sq - K*K)/a0; a2 = (K*K - d1*K + w0_sq)/a0; bv0 = (g0*K)/a0

# Check ch2 ThieleSmall params in AID37_general!
print("=== ch2 LSM params (hi=14 and hi=1036) ===")
for k in sorted(params):
    hi = k >> 10
    if hi in (14, 15, 1036):
        name = params[k]["name"]
        if any(s in name for s in ["Rdc","Bl","Mms","Rms","Kms","Sd","Volts","Mask","Band","Gain","Res","Temp","Vel"]):
            print(f"  {k} (hi={hi}): {name} = {params[k]['val']}")

# Load TweeterResponse from flow-appl.plist (ChannelData[0] and ChannelData[1])
with open("/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist", "rb") as fp:
    pl = plistlib.load(fp)
irs = []
for ci in [0, 1]:
    raw = pl["ChannelData"][ci]["TweeterResponse"]
    ir = struct.unpack(f"<{len(raw)//4}f", raw)
    irs.append((ir, pl["ChannelData"][ci]["TweeterGain"]))
    # Also check PressureResponse if present
    print(f"ChannelData[{ci}] keys:", list(pl["ChannelData"][ci].keys()))

def H_ir_db(ir, gain, freq):
    re=im=0.0; w=2*math.pi*freq/fs
    for n, h in enumerate(ir): re += h*math.cos(w*n); im -= h*math.sin(w*n)
    return 20*math.log10(max(1e-12, math.hypot(re,im)*gain))

# Measure Oracle E_mask for a FIXED-AMPLITUDE (amp = 0.05) pure sine at f = 3000..12000 Hz (step 300 Hz)
# using a narrow 1-bin window [f-50, f+50]!
N = 4096
print("\n=== Oracle E_mask(f) for fixed amp=0.05 sine (1-bin window [f-50..f+50]) vs TweeterResponse[0/1] ===")
for f in [3000, 3300, 3600, 3900, 4200, 4500, 4800, 5100, 5400, 6000, 6600, 7200, 8100, 9000, 10500, 12000]:
    x4 = array('f', [0.0]*(4*N))
    for i in range(N):
        x4[4*i] = 0.8 * math.sin(2*math.pi*450.0*i/fs)
        x4[4*i + 2] = 0.05 * math.sin(2*math.pi*f*i/fs)
    ov = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048577, 1.0),
        ("LSM", 1058838, 60.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
        ("LSM", 1058825, 0.05), ("LSM", 1058826, 0.55), ("LSM", 1058827, 1.05),
        ("LSM", 1058828, 0.0),  ("LSM", 1058829, 50.0), ("LSM", 1058830, 100.0), ("LSM", 1058831, 120.0),
        ("LSM", 1058821 + 2048, float(f - 50)), ("LSM", 1058822 + 2048, float(f + 50)),
        ("LSM", 1058823 + 2048, 0.001), ("LSM", 1058824 + 2048, 0.001), ("LSM", 1058843 + 2048, 1.0),
    ]
    y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    blk = 12; num=den=0.0
    for k in range(200, 255):
        t=blk*256+k; u=0.8*math.sin(2*math.pi*450.0*(t-352)/fs); num+=y0[t]*u; den+=u*u
    tb=blk*256; z1=z2=0.0; pk=0.0
    for r in range(0, 448):
        u=0.8*math.sin(2*math.pi*450.0*(tb+r-352)/fs); vv=u*vfs
        yy=bv0*vv+z1; z1=-a1*yy+z2; z2=-bv0*vv-a2*yy
        if r>=160 and abs(yy)>pk: pk=abs(yy)
    e = ((num/den)*pk - 0.05) / 0.01
    h0 = H_ir_db(irs[0][0], irs[0][1], f)
    h1 = H_ir_db(irs[1][0], irs[1][1], f)
    print(f"  f={f:5d} Hz: E_or={e:6.2f} dB  H_tw0={h0:+6.2f} (diff={e-h0:6.2f})  H_tw1={h1:+6.2f} (diff={e-h1:6.2f})")
