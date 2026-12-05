import sys, json, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle
from stages.stage05_tone2 import Stage05Tone2

cap25 = '/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff'
x2 = oracle.read_f32(f'{cap25}/04_XTC.f32')
nf = len(x2) // 2

off8 = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 8]
y_ora = oracle.run_box('Tone2', x2, in_ch=2, block_size=512, mvsc=0.25, overrides=off8)

ov_map = {14 + s*10: 1.0 for s in range(25) if s != 8}
st = Stage05Tone2(mvsc=0.25, overrides=ov_map)
y_mine = st.process_interleaved(x2, block_size=512)

# Find top error blocks and print x_rms, y_ora_rms, y_mine_rms, err_rms, max_err!
blk_errs = []
for bi in range(4, nf//512):
    p = bi*512
    se = sx = so = sm = mx = 0.0
    for k in range(512):
        i = p + k
        for c in range(2):
            xv = x2[2*i+c]; ov = y_ora[2*i+c]; mv = y_mine[2*i+c]
            d = abs(mv - ov)
            se += d*d; sx += xv*xv; so += ov*ov; sm += mv*mv
            if d > mx: mx = d
    blk_errs.append((se, bi, p, math.sqrt(sx/1024), math.sqrt(so/1024), math.sqrt(sm/1024), mx))

print("Top 15 worst error blocks in Slot 8 (v025):")
print("blk   frame  |  x_rms  ora_rms mine_rms | gain_ora gain_mine | max_err")
for se, bi, p, xr, or_, mr, mx in sorted(blk_errs, reverse=True)[:15]:
    go = 20*math.log10((or_+1e-12)/(xr+1e-12))
    gm = 20*math.log10((mr+1e-12)/(xr+1e-12))
    print(f"{bi:4d} {p:7d} | {xr:6.4f}  {or_:6.4f}   {mr:6.4f} | {go:+8.3f}  {gm:+8.3f} | {mx:.5f}")

# Print chronological trajectory around the worst block!
worst_bi = sorted(blk_errs, reverse=True)[0][1]
print(f"\nChronological trajectory around worst block {worst_bi} ({worst_bi-6}..{worst_bi+14}):")
for se, bi, p, xr, or_, mr, mx in blk_errs:
    if worst_bi - 6 <= bi <= worst_bi + 14:
        go = 20*math.log10((or_+1e-12)/(xr+1e-12))
        gm = 20*math.log10((mr+1e-12)/(xr+1e-12))
        print(f"{bi:4d} {p:7d} | x={xr:6.4f} ({20*math.log10(xr+1e-12):+5.1f}dB) | g_ora={go:+7.3f} g_mine={gm:+7.3f} diff={gm-go:+7.3f} | max_err={mx:.5f}")
