import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
P0 = 1034 * 1024
params = oracle.get_box_params("AID37_general", "LSM")
ov_tmp = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0),
]

# Print bank 3, 6, 12, 18 electrical & thermal parameters for woofer (ch0) and tweeter (ch2)!
print("=== Woofer (ch0) electrical params across banks 3, 6, 12 ===")
for bank in (3, 6, 12):
    base = bank * 1024
    items = []
    for off in range(20):
        pid = base + off
        if pid in params:
            nm = params[pid]["name"]
            if any(k in nm for k in ("Rdc", "Le", "LR2", "Bl", "Mms", "Rms", "Kms")):
                items.append(f"{nm}={params[pid]['val']:.5g}")
    print(f"  bank {bank:2d} ({base}): " + ", ".join(items))

print("\n=== Test WHICH params affect Woofer TempOnly at 2500 Hz (b_hard=223) and 1000 Hz (b_hard=214)! ===")
Nt = int(1.6 * SR)
def get_bhard(freq, extra_ovs=None):
    x = array.array("f", [0.0] * (Nt * 4))
    for i in range(Nt):
        x[i*4 + 0] = 0.85 * math.sin(2.0 * math.pi * freq * i / SR)
    ovs = list(ov_tmp) + (extra_ovs or [])
    yu = oracle.deinterleave(oracle.run_box("LSM", x, in_ch=4, block_size=256, protection="off", overrides=[("LSM", 1048587, 0.0)]), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", x, in_ch=4, block_size=256, protection="default", overrides=ovs), 4)[0]
    for b in range(5, Nt//256):
        i0, i1 = b*256, (b+1)*256
        g = math.sqrt(sum(yo[k]**2 for k in range(i0,i1)) / max(sum(yu[k]**2 for k in range(i0,i1)), 1e-12))
        if g < 0.90: return b
    return -1

# Find exact bank 6 / bank 12 Le/Le2/RLe2 param IDs
for bank in (3, 6, 12):
    base = bank * 1024
    for off in range(25):
        pid = base + off
        if pid in params and ("LR2" in params[pid]["name"] or "Le" in params[pid]["name"] or "Rdc" in params[pid]["name"]):
            print(f"  pid={pid} (bank {bank}+{off}): {params[pid]['name']} = {params[pid]['val']}")

print("\n--- Override tests on Woofer 2500 Hz (stock b_hard=223) & 1000 Hz (stock b_hard=214) ---")
tests = [
    ("stock", []),
    ("ParasiticRes=0.0", [("LSM", P0 + 1, 0.0)]),
    ("ParasiticRes=2.0", [("LSM", P0 + 1, 2.0)]),
    ("bank6 EnableLR2=0", [("LSM", 6*1024 + 13, 0.0)]),
    ("bank12 EnableLR2=0", [("LSM", 12*1024 + 13, 0.0)]),
    ("bank6 Le=0", [("LSM", 6*1024 + 16, 0.0), ("LSM", 6*1024 + 17, 0.0)]),
    ("bank6 RLe2=100", [("LSM", 6*1024 + 15, 100.0)]),
    ("bank6 Le2=0", [("LSM", 6*1024 + 17, 0.0)]),
]
for lbl, ov in tests:
    b1k = get_bhard(1000.0, ov)
    b25 = get_bhard(2500.0, ov)
    print(f"  {lbl:22s}: b_hard(1000Hz)={b1k:3d}  b_hard(2500Hz)={b25:3d}")

# Also test Woofer across a wide frequency sweep: 100, 200, 521, 1000, 2500, 5000, 10000 Hz!
print("\n--- Wide freq sweep of Woofer b_hard: Oracle vs Ours ---")
for f in (100.0, 200.0, 521.0, 1000.0, 2500.0, 5000.0, 10000.0):
    x = array.array("f", [0.0] * (int(2.5*SR) * 4))
    for i in range(int(2.5*SR)): x[i*4] = 0.85 * math.sin(2.0 * math.pi * f * i / SR)
    yu = oracle.deinterleave(oracle.run_box("LSM", x, in_ch=4, block_size=256, protection="off", overrides=[("LSM", 1048587, 0.0)]), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", x, in_ch=4, block_size=256, protection="default", overrides=ov_tmp), 4)[0]
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_tmp)
    ym = oracle.deinterleave(st.process_interleaved(x, in_ch=4, block_size=256), 4)[0]
    def fb(sig):
        for b in range(5, len(sig)//256):
            i0, i1 = b*256, (b+1)*256
            if math.sqrt(sum(sig[k]**2 for k in range(i0,i1))/max(sum(yu[k]**2 for k in range(i0,i1)),1e-12)) < 0.90: return b
        return -1
    print(f"  f={f:7.1f}Hz: Oracle b_hard={fb(yo):3d}  Ours b_hard={fb(ym):3d}  (ratio O/M = {fb(yo)/max(fb(ym),1):.4f})")
