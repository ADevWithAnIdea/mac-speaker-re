import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
sys.path.insert(0, "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
import p31_test_full_model_5clips as m
import p33_fix_b3_bugs as m33

for clip in ("system_sounds", "speech", "stepped_pink", "step_transients", "music_synth"):
    m33.eval_clean(W_init=14.0, hist_dec=0.980, rel_gate=18.0,
                   b3_off=0.691, deadband_up=0.0, deadband_dn=0.0, verbose_clip=clip)
