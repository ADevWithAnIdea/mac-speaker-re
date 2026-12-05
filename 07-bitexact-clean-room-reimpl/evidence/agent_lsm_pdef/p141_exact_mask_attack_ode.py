import sys, math, random
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

p = oracle.get_box_params("AID37_general", "LSM")
fs=48000.0; rdc=p[12289]["val"]; bl=p[12292]["val"]; mms=p[12293]["val"]*1e-3
rms_m=p[12294]["val"]; kms=p[12295]["val"]; vfs=p[1058816]["val"]
g0=bl/(rdc*mms); d1=(rms_m+bl*bl/rdc)/mms; w0_sq=kms/mms
K=2.0*fs; a0=K*K+d1*K+w0_sq; a1=2*(w0_sq-K*K)/a0; a2=(K*K-d1*K+w0_sq)/a0; bv0=g0*K/a0

N = 7680; amp0 = 0.8; rng = random.Random(123)
wn = [0.05*rng.gauss(0,1) for _ in range(N)]
# Silence for b0..b4 (0..1279), WN for b5..b20 (1280..5119), Silence for b20..b30 (5120..7679)
sig = [wn[i] if 1280 <= i < 5120 else 0.0 for i in range(N)]

def run_ode(name, ma, mr, maf, mar):
    x4 = array("f", [0.0]*(4*N))
    for i in range(N): x4[4*i] = amp0*math.sin(2*math.pi*450.0*i/fs); x4[4*i+2] = sig[i]
    ov=[("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0),("LSM",1048577,1.0),("LSM",1058838,60.0),("LSM",1058839,0.0),("LSM",1058840,0.0),("LSM",1058825,0.05),("LSM",1058826,0.55),("LSM",1058827,1.05),("LSM",1058828,0.0),("LSM",1058829,50.0),("LSM",1058830,100.0),("LSM",1058831,120.0),("LSM",1058823+2048,ma),("LSM",1058824+2048,mr),("LSM",1058843+2048,maf),("LSM",1058844+2048,mar)]
    y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    es = []
    for blk in range(4, 28):
        num=den=0.0
        for k in range(200,255): t=blk*256+k; u=amp0*math.sin(2*math.pi*450.0*(t-352)/fs); num+=y0[t]*u; den+=u*u
        tb=blk*256; z1=z2=0.0; pk=0.0
        for r in range(0,448):
            u=amp0*math.sin(2*math.pi*450.0*(tb+r-352)/fs); vv=u*vfs
            yy=bv0*vv+z1; z1=-a1*yy+z2; z2=-bv0*vv-a2*yy
            if r>=160 and abs(yy)>pk: pk=abs(yy)
        es.append(((num/den)*pk - 0.05)/0.01)
    print(f"\n{name}:")
    print("  atk b4..19 : " + " ".join(f"{v:5.1f}" for v in es[:16]))
    print("  rel b20..27: " + " ".join(f"{v:5.1f}" for v in es[16:]))

run_ode("DEFAULT (ma=0.075, mr=0.300, maf=15, mar=75)", 0.075, 0.300, 15.0, 75.0)
run_ode("maf=75  (ma=0.075, mr=0.300, maf=75, mar=75)", 0.075, 0.300, 75.0, 75.0)
run_ode("maf=1   (ma=0.075, mr=0.300, maf=1,  mar=75)", 0.075, 0.300,  1.0, 75.0)
run_ode("ma=0.02 (ma=0.020, mr=0.300, maf=15, mar=75)", 0.020, 0.300, 15.0, 75.0)
run_ode("mar=20  (ma=0.075, mr=0.300, maf=15, mar=20)", 0.075, 0.300, 15.0, 20.0)
run_ode("mar=150 (ma=0.075, mr=0.300, maf=15, mar=150)",0.075, 0.300, 15.0, 150.0)
