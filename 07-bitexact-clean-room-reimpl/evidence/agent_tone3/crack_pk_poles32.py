import json, os, subprocess

sc = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'
pk20 = json.load(open(f'{sc}/all20_peaking_exact.json'))
cl14 = json.load(open(f'{sc}/clean_pk_cases.json'))

# Inspect pk20 schema
print("pk20 type:", type(pk20), "len:", len(pk20))
if isinstance(pk20, list):
    print("pk20[0]:", pk20[0])
elif isinstance(pk20, dict):
    k0 = list(pk20.keys())[0]
    print("pk20[k0]:", k0, pk20[k0])
