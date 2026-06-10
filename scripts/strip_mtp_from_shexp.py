#!/usr/bin/env python3
"""Strip the 6 mxfp4 MTP shared-expert tensors from shexp_mxfp4.safetensors so the
MTP shared expert is sourced only from the base bf16 shard (-00094). The sglang
loader reads ALL shard files in the dir, so index surgery alone is insufficient."""
import os
from safetensors import safe_open
from safetensors.torch import save_file

SRC = "/workspace/Qwen3.5-397B-A17B-MXFP4-FSE/shexp_mxfp4.safetensors"
DST_DIR = "/workspace/Qwen3.5-397B-A17B-MXFP4-FSE-mtpfix"
DST = os.path.join(DST_DIR, "shexp_mxfp4_nomtp.safetensors")

tensors = {}
with safe_open(SRC, framework="pt") as sf:
    for k in sf.keys():
        if "mtp" in k:
            continue  # drop the erroneously-quantized mtp shared expert
        tensors[k] = sf.get_tensor(k)

save_file(tensors, DST)
print("wrote", DST, "tensors:", len(tensors))

# Replace the symlink in mtpfix dir to point at the filtered file
link = os.path.join(DST_DIR, "shexp_mxfp4.safetensors")
if os.path.lexists(link):
    os.remove(link)
os.symlink(DST, link)
print("relinked", link, "->", os.readlink(link))
