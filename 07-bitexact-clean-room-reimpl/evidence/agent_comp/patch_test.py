with open("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_comp/proto_comp.c") as f:
    s = f.read()

# 1. Change hold_dec to holds[band_idx] / bd->stride + 1
s = s.replace("bd->hold_dec = holds[band_idx] / bd->stride;", "bd->hold_dec = holds[band_idx] / bd->stride + 1;")
# 2. Also add 3-tier vectorized 50Hz LPF (8-wide -> 4-wide -> scalar) inside band_process_stereo!
# First test just hold_dec + 1!
with open("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_comp/proto_comp2.c", "w") as f:
    f.write(s)
