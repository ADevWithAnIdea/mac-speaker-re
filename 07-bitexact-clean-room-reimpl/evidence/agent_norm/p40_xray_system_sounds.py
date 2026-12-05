import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
sys.path.insert(0, "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
import p31_test_full_model_5clips as m
import p39_test_exact_catchup_5clips as m39

SR = 48000
pf64, p512, L_ref, blk_energy = m.CACHE["system_sounds"]

# Print EVERY 512-sample block of system_sounds where L_ref jumps or changes meaningfully!
print("=== SYSTEM_SOUNDS FULL TIMELINE OF ORACLE L_ref EVENTS ===")
prev_L = -18.0
for b in range(len(p512)):
    L_in = 10.0 * math.log10(max(p512[b], 1e-18)) - 0.691
    Lr = L_ref[b]
    if Lr is not None:
        dL = Lr - prev_L
        if abs(dL) > 0.08 or (b % 40 == 0):
            print(f"  b={b:4d} (t={b*512/SR:5.2f}s, %8={b%8}): in={L_in:6.1f} | L_ref={Lr:8.4f} (dL={dL:+7.4f})")
        prev_L = Lr

# Also run eval_v3 verbose on system_sounds!
m39.eval_v3(win_len=8, b3_delay=2, hist_dec=0.980, gate_on_raw_abs=True, gate_on_raw_rel=False, verbose_clip="system_sounds")
