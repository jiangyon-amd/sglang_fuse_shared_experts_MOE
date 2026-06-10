#!/usr/bin/env python3
"""
Build the MXFP4 shared-expert shard for FSE (shared-expert fusion).

Reads the bf16 shared_expert.{gate,up,down}_proj from the AMD MXFP4 base model
and re-quantizes each with the *aiter convention* (get_torch_quant per_1x32 ->
fp4x2 packed uint8 + e8m0 weight_scale). This is the SAME convention the aiter
fused-MoE kernel expects, so the shared expert can be loaded into the fused MoE
slot (E+1) and computed by the grouped a4w4 kernel together with the routed experts.

Output: a single safetensors shard with keys
  model.language_model.layers.{N}.mlp.shared_expert.{gate,up,down}_proj.weight        (uint8, packed)
  model.language_model.layers.{N}.mlp.shared_expert.{gate,up,down}_proj.weight_scale  (uint8, e8m0)

Usage:
  python build_mxfp4_shared_shard.py <BASE_MODEL_DIR> <OUT_SHARD.safetensors>
"""
import sys, json, glob, torch
import aiter
from aiter import QuantType, dtypes
import safetensors.torch as st

BASE = sys.argv[1]
OUT  = sys.argv[2]

baseidx = json.load(open(glob.glob(f"{BASE}/*.index.json")[0]))["weight_map"]
tq = aiter.get_torch_quant(QuantType.per_1x32)
cache = {}

def bget(n):
    sh = baseidx[n]
    if sh not in cache:
        cache[sh] = st.load_file(f"{BASE}/{sh}")
    return cache[sh][n]

# all shared_expert proj weights (bf16) in the base model
keys = [k for k in baseidx
        if "shared_expert." in k and k.endswith(".weight")
        and not k.startswith("mtp")  # keep MTP draft shared_expert bf16 (no mxfp4)
        and any(p in k for p in ("gate_proj", "up_proj", "down_proj"))]
print(f"quantizing {len(keys)} shared-expert proj weights (aiter per_1x32 -> fp4x2)")

out = {}
for k in keys:
    bf = bget(k).cuda().to(torch.bfloat16)
    q, s = tq(bf, quant_dtype=dtypes.fp4x2)
    out[k] = q.view(torch.uint8).cpu()
    out[k + "_scale"] = s.view(torch.uint8).cpu()
    del bf

st.save_file(out, OUT)
print(f"saved {OUT}  ({len(out)} tensors)")
