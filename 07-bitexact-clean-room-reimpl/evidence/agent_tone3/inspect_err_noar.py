import sys, array, math, ctypes
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

sc = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'
lib_d = ctypes.CDLL(f'{sc}/libdyn_gen.dylib')
lib_d.run_dyn15_gen.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_int,
    ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double
]
lib_d.run_dyn17_noar.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int
]

# 1. Inspect Tone1 noAR worst blocks!
cap = '/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff'
x1 = oracle.read_f32(f'{cap}/02_VirtBass.f32')
y1_noar = oracle.run_box('Tone1', x1, in_ch=2, block_size=512, overrides=[('Tone1', 618, 0.0)])
y1_hp3  = oracle.run_box('Tone1', x1, in_ch=2, block_size=512, overrides=[('Tone1', 24, 1.0)])
nf = len(x1) // 2
L = array.array('f', y1_hp3[0::2]); R = array.array('f', y1_hp3[1::2])
pL = (ctypes.c_float * nf).from_buffer(L); pR = (ctypes.c_float * nf).from_buffer(R)
lib_d.run_dyn15_gen(pL, pR, nf, 512, 48000.0, 574.7650146484375, 1.6, -6.0, 2.0, -25.7483, 100.0, 200.0, 0, 4, 0.3, 18.5, 4.0, 2.0, 0.1178)
pred1 = array.array('f', [0.0]*len(x1)); pred1[0::2] = L; pred1[1::2] = R

print("=== Tone1 noAR worst 10 blocks (512 samples) ===")
blks = []
for b in range(8, nf // 512):
    s = b * 512; e = s + 512
    er = math.sqrt(sum((pred1[2*i] - y1_noar[2*i])**2 for i in range(s, e)) / 512)
    blks.append((er, b))
blks.sort(reverse=True)
for er, b in blks[:10]:
    s = b*512; e = s+512
    pin = math.sqrt(sum(y1_hp3[2*i]**2 for i in range(s, e))/512)
    por = math.sqrt(sum(y1_noar[2*i]**2 for i in range(s, e))/512)
    ppr = math.sqrt(sum(pred1[2*i]**2 for i in range(s, e))/512)
    print(f"  blk {b:4d} (t={s/48000:6.3f}s): err_rms={er:.5f} | in={20*math.log10(pin+1e-12):+6.2f}dB  ora_g={20*math.log10((por+1e-12)/(pin+1e-12)):+6.3f}  pred_g={20*math.log10((ppr+1e-12)/(pin+1e-12)):+6.3f}  diff={20*math.log10((ppr+1e-12)/(por+1e-12)):+.3f}dB")

# 2. Inspect Tone2 Solo Slot 8 (v050) worst 10 blocks!
x2 = oracle.read_f32(f'{cap}/04_XTC.f32')
other_off = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 8]
y8 = oracle.run_box('Tone2', x2, in_ch=2, block_size=512, mvsc=0.50, overrides=other_off)
L2 = array.array('f', x2[0::2]); R2 = array.array('f', x2[1::2])
pL2 = (ctypes.c_float * nf).from_buffer(L2); pR2 = (ctypes.c_float * nf).from_buffer(R2)
lib_d.run_dyn17_noar(pL2, pR2, nf, 512, 48000.0, 372.671, 7.5338, 2.5, -14.6952, 4, 0.3, 18.5, 4.0, 2.0, 0.1178, 2)
pred8 = array.array('f', [0.0]*len(x2)); pred8[0::2] = L2; pred8[1::2] = R2

print("\n=== Tone2 Solo Slot 8 (v050) worst 10 blocks ===")
blks = []
for b in range(8, nf // 512):
    s = b * 512; e = s + 512
    er = math.sqrt(sum((pred8[2*i] - y8[2*i])**2 for i in range(s, e)) / 512)
    blks.append((er, b))
blks.sort(reverse=True)
for er, b in blks[:10]:
    s = b*512; e = s+512
    pin = math.sqrt(sum(x2[2*i]**2 for i in range(s, e))/512)
    por = math.sqrt(sum(y8[2*i]**2 for i in range(s, e))/512)
    ppr = math.sqrt(sum(pred8[2*i]**2 for i in range(s, e))/512)
    print(f"  blk {b:4d} (t={s/48000:6.3f}s): err_rms={er:.5f} | in={20*math.log10(pin+1e-12):+6.2f}dB  ora_g={20*math.log10((por+1e-12)/(pin+1e-12)):+6.3f}  pred_g={20*math.log10((ppr+1e-12)/(pin+1e-12)):+6.3f}  diff={20*math.log10((ppr+1e-12)/(por+1e-12)):+.3f}dB")
