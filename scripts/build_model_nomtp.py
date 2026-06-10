#!/usr/bin/env python3
"""
Assemble the FSE-ready MXFP4 model dir from the AMD base + the mxfp4 shared shard.

Result = AMD base (bf16 self_attn + bf16 linear_attn + mxfp4 routed MoE) with the
shared expert replaced by the mxfp4 FSE shard, and config edited so the shared
expert is quantized (mxfp4) -> FSE will fuse it into the MoE as slot E+1.

Steps:
  1. symlink all base shards + tokenizer/aux files into NEW dir
  2. symlink the mxfp4 shared shard
  3. write a merged index (shared_expert.* -> mxfp4 shard, + weight_scale keys)
  4. edit config: remove shared_expert proj from quantization_config.exclude
     (so it becomes mxfp4 & FSE-fusable); keep self_attn/linear_attn excluded (bf16)

Usage:
  python build_model.py <BASE_MODEL_DIR> <MXFP4_SHARED_SHARD.safetensors> <NEW_MODEL_DIR>
Then launch with FSE ON (default) + the qwen3_5.py skip-patch applied.
"""
import sys, os, json, glob
import safetensors.torch as st

BASE  = os.path.abspath(sys.argv[1])
SHARD = os.path.abspath(sys.argv[2])
NEW   = os.path.abspath(sys.argv[3])
os.makedirs(NEW, exist_ok=True)

# 1. symlink base weight shards
for f in glob.glob(f"{BASE}/*.safetensors"):
    dst = f"{NEW}/{os.path.basename(f)}"
    if not os.path.exists(dst):
        os.symlink(os.path.realpath(f), dst)

# 2. aux files (tokenizer, generation cfg, etc.) -- everything except config.json/index
for name in ["generation_config.json", "tokenizer.json", "tokenizer_config.json",
             "merges.txt", "vocab.json", "chat_template.jinja",
             "preprocessor_config.json", "video_preprocessor_config.json"]:
    src = f"{BASE}/{name}"
    if os.path.exists(src) and not os.path.exists(f"{NEW}/{name}"):
        os.symlink(os.path.realpath(src), f"{NEW}/{name}")

# 2b. symlink the mxfp4 shared shard
shard_name = os.path.basename(SHARD)
if not os.path.exists(f"{NEW}/{shard_name}"):
    os.symlink(SHARD, f"{NEW}/{shard_name}")

# 3. merged index: base index + shared_expert.* -> mxfp4 shard
bidx = json.load(open(glob.glob(f"{BASE}/*.index.json")[0]))
wm = dict(bidx["weight_map"])
sh = st.load_file(SHARD)
for k in sh.keys():
    wm[k] = shard_name           # override .weight, add .weight_scale
json.dump({"metadata": bidx.get("metadata", {}), "weight_map": wm},
          open(f"{NEW}/model.safetensors.index.json", "w"))
print(f"index: {len(wm)} keys ({len(sh)} from mxfp4 shared shard)")

# 4. config: un-exclude shared_expert proj so it is quantized mxfp4 (=> FSE fusable)
cfg = json.load(open(f"{BASE}/config.json"))
q = cfg["quantization_config"]
before = len(q["exclude"])
q["exclude"] = [e for e in q["exclude"]
                if not ("shared_expert." in e and not e.startswith("mtp") and
                        any(e.endswith(p) for p in ["gate_proj", "up_proj", "down_proj"]))]
json.dump(cfg, open(f"{NEW}/config.json", "w"), indent=2)
print(f"config exclude: {before} -> {len(q['exclude'])} (un-excluded shared_expert proj)")
print(f"DONE: {NEW}")
print("Launch with FSE ON (default, no --disable-shared-experts-fusion) and the qwen3_5.py skip-patch applied.")
