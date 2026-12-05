import sys, math, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef, _build_admittance_iir

SR = 48000.0; P0 = 1034*1024; P2 = 1036*1024
ps = oracle.get_box_params("AID37_general", "LSM")
st = Stage10bLSMPdef.from_lsm_params(ps)

# 1. Check ZOH Y(z) frequency response on Woofer (bank 6) & Tweeter (bank 7)!
for name, base, freqs in [("Woofer(b6)", 6144, [100, 521, 1000, 5000, 10000, 15000, 20000]),
                          ("Tweeter(b7)", 7168, [1000, 4000, 8000, 12000, 16000, 20000])]:
    yb, ya = _build_admittance_iir(
        ps[base+1]["val"], ps[base+4]["val"], ps[base+5]["val"], ps[base+6]["val"], ps[base+7]["val"],
        ps[base+13]["val"] > 0.5, ps[base+15]["val"], ps[base+16]["val"], ps[base+17]["val"], SR
    )
    print(f"=== {name} ZOH IIR ===")
    print(f"  yb = {[round(x,6) for x in yb]}")
    print(f"  ya = {[round(x,6) for x in ya]}")
    for f in freqs:
        z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
        zm = [z**(-k) for k in range(5)]
        H = sum(yb[k]*zm[k] for k in range(5)) / sum(ya[k]*zm[k] for k in range(5))
        print(f"  f={f:5d} Hz: Re(H)={H.real:.5f}, |H|={abs(H):.5f}  (1/Rdc={1/ps[base+1]['val']:.5f})")

# 2. Check WN@-42 dBFS masking output of C vs Oracle!
rng = random.Random(42); N = 24000
x0 = [0.20*math.sin(2*math.pi*521*n/SR) for n in range(N)]
x2 = [rng.gauss(0.0, 10**(-42/20.0)) for n in range(N)]
z = [0.0]*N
inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", x2), array.array("f", z)])
ovs = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0)]
yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
ps2 = oracle.get_box_params("AID37_general", "LSM")
for _, pid, val in ovs: ps2[pid]["val"] = val
st2 = Stage10bLSMPdef.from_lsm_params(ps2)
yg = oracle.deinterleave(st2.process_interleaved(inp, 4, block_size=256), 4)[0]
print("\n=== WN@-42 dBFS ch0 RMS per block (Oracle vs C) ===")
for b in [5, 10, 20, 40, 60, 80, 90]:
    i0, i1 = b*256, (b+1)*256
    ro = math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/256)
    rg = math.sqrt(sum(yg[k]**2 for k in range(i0,i1))/256)
    print(f"  b={b:2d}: or={ro:.5f}, got={rg:.5f} (ratio={rg/ro:.4f})")

# 3. Check TempOnly tweeter b_soft & b_hard (Oracle vs C)!
Nt = 1152000 // 4; zt = [0.0]*Nt
xt2 = [0.25*math.sin(2*math.pi*4000*n/SR) if n < 144000 else 0.0 for n in range(Nt)]
inpt = oracle.interleave([array.array("f", zt), array.array("f", zt), array.array("f", xt2), array.array("f", zt)])
ovt = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048584,1.0)]
yot = oracle.deinterleave(oracle.run_box("LSM", inpt, 4, block_size=256, protection="default", overrides=ovt), 4)[2]
pst = oracle.get_box_params("AID37_general", "LSM")
for _, pid, val in ovt: pst[pid]["val"] = val
stt = Stage10bLSMPdef.from_lsm_params(pst)
ygt = oracle.deinterleave(stt.process_interleaved(inpt, 4, block_size=256), 4)[2]
print("\n=== TempOnly tweeter 4kHz@0.25 gain around b_soft & b_hard ===")
for b in [125, 128, 130, 180, 183, 184, 185, 186, 187, 190, 200, 390, 396, 400, 500]:
    i0, i1 = b*256, (b+1)*256
    ro = math.sqrt(sum(yot[k]**2 for k in range(i0,i1))/256) / (0.25/math.sqrt(2))
    rg = math.sqrt(sum(ygt[k]**2 for k in range(i0,i1))/256) / (0.25/math.sqrt(2))
    print(f"  b={b:3d}: g_or={ro:.4f}, g_got={rg:.4f}")
