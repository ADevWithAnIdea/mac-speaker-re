import sys, math, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P2 = 1036*1024
ps = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(ps); cfg2 = st0.cfg_c.ch[2]
ir = [cfg2.tweeter_resp[i] for i in range(1024)]; tg = cfg2.tweeter_gain
hann = [0.5*(1 - math.cos(2*math.pi*i/640.0)) for i in range(640)]
wnorm = sum(w*w for w in hann)

N = 24000
rng2 = random.Random(42)
phases = [rng2.uniform(0, 2*math.pi) for _ in range(320)]
unit_noise = [sum(math.cos(2*math.pi*k*n/640.0 + phases[k]) for k in range(36, 140)) / math.sqrt(104*0.5) for n in range(640)]
s_flat = [10.0**(-30/20.0) * unit_noise[i % 640] for i in range(N)]
rng7 = random.Random(7)
s_wn42 = [10.0**(-42/20.0) * rng7.gauss(0.0, 1.0) for i in range(N)]
rng8 = random.Random(7)
s_wn30 = [10.0**(-30/20.0) * rng8.gauss(0.0, 1.0) for i in range(N)]

oracle_e = {"Flat -30dBFS": 61.60, "WN -42dBFS": 47.44, "WN -30dBFS": 59.03}
print("=== Test Winsor75 vs Bot75 vs P75*N on Flat -30, WN -42, WN -30 ===")
for lbl, sig in [("Flat -30dBFS", s_flat), ("WN -42dBFS", s_wn42), ("WN -30dBFS", s_wn30)]:
    oe = oracle_e[lbl]
    sb = sw = sp75 = 0.0; cnt = 0
    for start in range(N - 20*640, N - 640, 640):
        pa = [sum(sig[start+i-k]*ir[k] for k in range(1024))*tg for i in range(640)]
        seg = [pa[i]*hann[i] for i in range(640)]
        pwrs = []
        for k in range(40, 134):
            re = sum(seg[n]*math.cos(2*math.pi*k*n/640.0) for n in range(640))
            im = sum(seg[n]*math.sin(2*math.pi*k*n/640.0) for n in range(640))
            pwrs.append(2.0*(re*re+im*im)/(640.0*wnorm*4e-10))
        pwrs.sort(); n75 = len(pwrs) - len(pwrs)//4
        p75 = pwrs[n75 - 1]
        sb += 10*math.log10(sum(pwrs[:n75]))
        sw += 10*math.log10(sum(pwrs[:n75]) + (len(pwrs) - n75) * p75)
        sp75 += 10*math.log10(len(pwrs) * p75)
        cnt += 1
    sb /= cnt; sw /= cnt; sp75 /= cnt
    print(f"  {lbl:14s} (O={oe:5.2f}): bot75={sb:5.2f}(d={oe-sb:+5.2f})  winsor75={sw:5.2f}(d={oe-sw:+5.2f})  N*p75={sp75:5.2f}(d={oe-sp75:+5.2f})")

# Also check Winsor75 vs Bot75 on p198's 24/94 vs 94/94 tones (1 tone vs 24 tones vs 94 tones)!
# Remember p198/p199: 22/94 -> OFF, 24/94 -> 23.99 dB, 94/94 -> 44.53 dB (ratio = +20.54 dB!!)!
# Wait: for 24/94 EQUAL tones:
#   bot75: ONLY 1 bin (bin 70) is nonzero out of 70! sum = 1 * P -> 1/70 = -18.45 dB below 94/94!
#   winsor75: 1 bin + 24*P = 25 * P -> 25/94 = -5.75 dB below 94/94!
#   CHECK THAT!! In p198/p199, 24/94 -> 94/94 was +20.54 dB (NOT +5.75 dB)!!
#   SO IT IS 100% DEFINITELY bot75_sum (NOT winsor75), AND THE +3.1 dB ON WN vs FLAT MUST COME FROM SOMETHING ELSE!
print("\n=== Check 24/94 vs 94/94 ratio: bot75 = -18.5 dB, winsor75 = -5.8 dB (Oracle p198 was -20.5 dB!) ===")
# Check why WN -42dBFS was 47.44 dB in Oracle while raw_bot75 was 34.42 dB (+13.02 dB) vs Flat (+9.44 dB)!
# WAIT A SECOND!! Check our 2-state smoother + 10.5 dB hysteresis ON THE ACTUAL TIME SERIES of WN -42dBFS!
# Print the MAX of raw_bot75 over 35 frames of WN -42dBFS!
pa_all = [sum(s_wn42[n-k]*ir[k] for k in range(min(n+1, 1024)))*tg for n in range(N)]
vs = []
for h in range(N // 640):
    end = 256 + 640*h
    if end > N: break
    seg = [pa_all[end-640+i]*hann[i] if end-640+i >= 0 else 0.0 for i in range(640)]
    pwrs = []
    for k in range(40, 134):
        re = sum(seg[n]*math.cos(2*math.pi*k*n/640.0) for n in range(640))
        im = sum(seg[n]*math.sin(2*math.pi*k*n/640.0) for n in range(640))
        pwrs.append(2.0*(re*re+im*im)/(640.0*wnorm*4e-10))
    pwrs.sort(); n75 = len(pwrs) - len(pwrs)//4
    vs.append(10*math.log10(max(sum(pwrs[:n75]), 1e-22)))
print(f"WN -42dBFS raw_bot75 across 37 hops: mean={sum(vs[3:])/len(vs[3:]):.2f}, min={min(vs[3:]):.2f}, max={max(vs[3:]):.2f} (spread={max(vs[3:])-min(vs[3:]):.2f} dB!)")
# Simulate our 2-state smoother + 10.5 dB hysteresis on vs + offset!
dt = 640.0/48000.0; a_s = math.exp(-dt/0.075); a_f = math.exp(-dt/0.015); a_r = math.exp(-dt/0.300)
for off in (9.5, 10.5, 11.5, 12.0, 12.5):
    eo = es = 0.0
    for v0 in vs:
        v = v0 + off
        if v > eo:
            u = min(max((v - es)/75.0, 0.0), 1.0)
            ae = a_s + u*(a_f - a_s)
            eo = ae*eo + (1-ae)*v
        elif v < eo - 10.5:
            eo = a_r*eo + (1-a_r)*(v + 10.5)
        if v > es: es = a_s*es + (1-a_s)*v
        elif v < es - 10.5: es = a_r*es + (1-a_r)*(v + 10.5)
    print(f"  offset={off:4.1f} -> final e_out on WN-42 = {eo:.2f} dB (Oracle = 47.44 dB)")
