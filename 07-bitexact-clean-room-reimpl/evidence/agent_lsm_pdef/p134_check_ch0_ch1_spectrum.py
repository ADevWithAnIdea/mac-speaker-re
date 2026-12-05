import sys, math, struct, plistlib
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
with open("/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist", "rb") as fp:
    pl = plistlib.load(fp)
ir0 = struct.unpack("<1024f", pl["ChannelData"][0]["TweeterResponse"])
ir1 = struct.unpack("<1024f", pl["ChannelData"][1]["TweeterResponse"])
g0_tw = pl["ChannelData"][0]["TweeterGain"]
g1_tw = pl["ChannelData"][1]["TweeterGain"]

def h_db(ir, g, f):
    re=im=0.0; w=2*math.pi*f/fs
    for n, h in enumerate(ir): re+=h*math.cos(w*n); im-=h*math.sin(w*n)
    return 20*math.log10(max(1e-12, math.hypot(re,im)*g))

# Exact H_v(450 Hz) calibration for ch0 (hi=12) and ch1 (hi=13)!
def get_pk450(ch_idx, blk=12):
    base = (12 + ch_idx) * 1024
    rdc = params[base+1]["val"]; bl = params[base+4]["val"]; mms = params[base+5]["val"]*1e-3
    rms_m = params[base+6]["val"]; kms = params[base+7]["val"]; vfs = params[1058816 + ch_idx*1024]["val"]
    g0 = bl/(rdc*mms); d1 = (rms_m + bl*bl/rdc)/mms; w0_sq = kms/mms
    K = 2.0*fs; a0 = K*K + d1*K + w0_sq
    a1 = 2.0*(w0_sq - K*K)/a0; a2 = (K*K - d1*K + w0_sq)/a0; bv0 = (g0*K)/a0
    tb = blk*256; z1=z2=0.0; pk=0.0
    for r in range(0, 448):
        u = 0.8*math.sin(2*math.pi*450.0*(tb+r-352)/fs); vv = u*vfs
        yy = bv0*vv + z1; z1 = -a1*yy + z2; z2 = -bv0*vv - a2*yy
        if r >= 160 and abs(yy) > pk: pk = abs(yy)
    return pk

pk0 = get_pk450(0); pk1 = get_pk450(1)
N = 4096
print("   f(Hz) | E_ch0   H_tw0   d0     | E_ch1   H_tw1   d1     | E0-E1   H0-H1")
for f in range(3000, 6150, 150):
    es = []
    for pair, pk in [(0, pk0), (1, pk1)]:
        x4 = array('f', [0.0]*(4*N))
        for i in range(N):
            x4[4*i + pair] = 0.8 * math.sin(2*math.pi*450.0*i/fs)
            x4[4*i + pair + 2] = 0.05 * math.sin(2*math.pi*f*i/fs)
        w_off = pair * 1024; t_off = (pair + 2) * 1024
        ov = [
            ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
            ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
            ("LSM", 1048577, 1.0),
            ("LSM", 1058838 + w_off, 60.0), ("LSM", 1058839 + w_off, 0.0), ("LSM", 1058840 + w_off, 0.0),
            ("LSM", 1058825 + w_off, 0.05), ("LSM", 1058826 + w_off, 0.55), ("LSM", 1058827 + w_off, 1.05),
            ("LSM", 1058828 + w_off, 0.0),  ("LSM", 1058829 + w_off, 50.0), ("LSM", 1058830 + w_off, 100.0), ("LSM", 1058831 + w_off, 120.0),
            ("LSM", 1058821 + t_off, float(f - 50)), ("LSM", 1058822 + t_off, float(f + 50)),
            ("LSM", 1058823 + t_off, 0.001), ("LSM", 1058824 + t_off, 0.001), ("LSM", 1058843 + t_off, 1.0),
        ]
        y = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[pair::4]
        blk=12; num=den=0.0
        for k in range(200,255):
            t=blk*256+k; u=0.8*math.sin(2*math.pi*450.0*(t-352)/fs); num+=y[t]*u; den+=u*u
        es.append(((num/den)*pk - 0.05) / 0.01)
    h0 = h_db(ir0, g0_tw, f); h1 = h_db(ir1, g1_tw, f)
    print(f"  {f:5d}  | {es[0]:6.2f}  {h0:+6.2f}  {es[0]-h0:6.2f} | {es[1]:6.2f}  {h1:+6.2f}  {es[1]-h1:6.2f} | {es[0]-es[1]:+6.2f}  {h0-h1:+6.2f}")
