import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
def bspline3(u):
    a = abs(u)
    if a < 1.0: return 2.0/3.0 - a*a + 0.5*a*a*a
    if a < 2.0: t = 2.0 - a; return t*t*t/6.0
    return 0.0
def pwl(L):
    if L <= -29.0: return 8.0
    if L <= -12.0: return -(8.0/17.0)*(L+12.0)
    return -(2.0/12.0)*(L+12.0)
def eval_bs(L):
    k0 = math.floor((L+12.0)/5.5)
    return sum(pwl(-12.0+5.5*k)*bspline3((L-(-12.0+5.5*k))/5.5) for k in range(k0-1, k0+3))
def inv_bs(gdb):
    lo, hi = -45.0, 20.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if eval_bs(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

print("=== 1. EXACT p_m KERNEL MEASUREMENT (1-block 512-samp pulse at b_p = 160..167 on -24 dBFS background) ===")
# Warmup at -24 dBFS for 200 blocks (k=25, ~2.1s) with p28=-24 so L_I=-24, L_d3_track=-24!
# Wait: at -24 dBFS, L_m = -24.025, L_fast = -23.33, L_fast - 2 = -25.33 < -24 -> rise-unlock would block rises!
# Trick to measure p_m WITHOUT rise-unlock interference:
# Put background at -14 dBFS (160 blks -> L_I settles near -14, wait: use p28=-14 so L_I = -14.025!),
# then drop to SILENCE (0.0) at b = 160 + d_off (for d_off = 0..7) so L_m DROPS (downward tracking is UNCONDITIONAL!!),
# and read L_ora(k) at k = 20..36!
# Even better: keep a -40 dBFS probe tone after b_drop so we can read L_ora(b) cleanly!
# Wait: at b_drop = 160 + off, if signal steps from -14 dBFS -> -40 dBFS:
#   - Before p_m sees the drop, L_m = -14.025 -> L_ora stays flat!
#   - As soon as the drop enters p_m's window, L_m drops below -14 -> L_I drops IMMEDIATELY (unconditional)!
#   - As soon as the entire -14 dBFS tone exits p_m's window, L_m drops to -40 < L_gate_ref - 20 -> L_I STOPS dropping!
for off in (0, 2, 4, 6):
    b_drop = 160 + off
    nb = 320
    a14 = 10.0**(-14.0/20.0); a40 = 10.0**(-40.0/20.0)
    x = array.array("f", [0.0]*(2*nb*512))
    for i in range(nb*512):
        amp = a14 if i < b_drop*512 else a40
        s = amp * math.sin(2.0*math.pi*1000.0*i/SR)
        x[2*i] = s; x[2*i+1] = s
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    # Extract L_ora at every k = 20..38 (b = k*8)
    Ls = []
    for k in range(20, 38):
        b = k*8
        i0, i1 = b*512+256, b*512+512
        ei = sum(x[2*(j-144)]**2 + x[2*(j-144)+1]**2 for j in range(i0, i1))
        er = sum(y[2*j]**2 + y[2*j+1]**2 for j in range(i0, i1))
        Ls.append((k, b - b_drop, inv_bs(10*math.log10(max(er/ei, 1e-18)))))
    # Print changes dL
    print(f"  b_drop={b_drop} (off={off}):")
    for idx in range(1, len(Ls)):
        k, db, L = Ls[idx]
        dL = L - Ls[idx-1][2]
        if abs(dL) > 0.0005 or (15 <= db <= 35) or (85 <= db <= 120):
            print(f"    k={k:2d} (b-b_drop={db:3d} blks): L={L:8.4f} dL={dL:+8.5f}")

print("\n=== 2. CHECK EXACT DELAY ON QUIET->LOUD STEP (like step_transients b=376 -> k=50!) ===")
# Background: 200 blks of -14 dBFS, then 176 blks of -40 dBFS (so L_I stays frozen at ~-14.5 while Lg drops to ~-24, gth=-44? No, keep -40 for 80 blks so Lg ~ -21, gth ~ -41? No, use -50 dBFS so Lm=-50 < gth!),
# then step UP to 0 dBFS at b_up = 320 + off!
# Wait: at b_up, 0 dBFS enters the boxcar, lifting Lm from -50 (gated out!) to ~-20 (above gth, BELOW L_I=-14.5 -> pulls L_I DOWN!)
for off in (0, 2, 4, 6):
    b_up = 320 + off
    nb = 400
    a14 = 10.0**(-14.0/20.0); a50 = 10.0**(-50.0/20.0); a0 = 0.5  # -6 dBFS so B1 = -13.3 < L_I? Wait use a14!
    # Use p28=-10, -10 dBFS for 160 blks, -50 dBFS for 160 blks, then -10 dBFS at b_up!
    a10 = 10.0**(-10.0/20.0)
    x = array.array("f", [0.0]*(2*nb*512))
    for i in range(nb*512):
        b = i // 512
        amp = a10 if (b < 160 or b >= b_up) else a50
        s = amp * math.sin(2.0*math.pi*1000.0*i/SR)
        x[2*i] = s; x[2*i+1] = s
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -10.0)])
    print(f"  b_up={b_up} (off={off}):")
    prev = None
    for k in range(40, 48):
        b = k*8
        i0, i1 = b*512+256, b*512+512
        ei = sum(x[2*(j-144)]**2 + x[2*(j-144)+1]**2 for j in range(i0, i1))
        er = sum(y[2*j]**2 + y[2*j+1]**2 for j in range(i0, i1))
        L = inv_bs(10*math.log10(max(er/ei, 1e-18)))
        dL = 0.0 if prev is None else L - prev
        prev = L
        print(f"    k={k:2d} (b-b_up={b-b_up:3d} blks): L={L:8.4f} dL={dL:+8.5f}")
