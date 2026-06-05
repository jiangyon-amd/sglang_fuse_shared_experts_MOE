# sglang — MXFP4 shared-expert + MoE fusion (FSE)

Enable **shared-expert fusion (FSE)** for the **MXFP4** Qwen3.5-397B-A17B model in sglang v0.5.12
(+ aiter) on MI350X (gfx950, TP=4). Fuses the always-on shared expert into the routed MoE as an extra
expert slot (E+1), so it is computed by the grouped a4w4 MoE kernel and shares the MoE's single all-reduce
instead of running as a separate dense GEMM + its own all-reduce.

**Result: lossless (+0 gsm8k) and a clean +2.6~13.5% throughput over the AMD base** (largest at low/mid
concurrency). See `results/results.md`.

## Background / problem
The AMD MXFP4 model quantizes only the routed MoE experts; the shared expert is **bf16** and runs as a
separate module. Turning FSE on (which sglang does by default) tries to fuse a bf16 shared expert into the
mxfp4 MoE and **crashes / produces garbage**. Two distinct issues had to be fixed:

1. **Loader** — even after providing an mxfp4 shared expert, the base shards still physically carry the
   original bf16 shared-expert weights; the default loader yields both and the bf16 (4096-wide) collides
   with the fused mxfp4 slot (2048-wide packed).
2. **Kernel config** — the mxfp4 a4w4 fused-MoE tuned config only had `expert=512, topk=10` rows. With FSE
   the MoE has `expert=513, topk=11`; the lookup missed → fell back to a kernel that is **wrong at small M
   (decode)** → garbage tokens. (Confirmed by unit test: garbage at M=1..8, correct at M≥16.)

## The four changes
1. **`patches/qwen3_5_fse_skip_patch.diff`** — loader skip-patch in `python/sglang/srt/models/qwen3_5.py`:
   skip the bf16 `shared_expert.*.weight` (dtype != uint8); load only the mxfp4 (uint8) variant. Applies
   whether FSE is on (fused slot E+1) or off (separate mxfp4 shared module).
2. **`configs/qwen3_5_397b_fp4_fmoe_513.csv`** — tuned a4w4 fused-MoE kernel rows for `expert=513, topk=11`
   at decode-critical small M (1,2,4,8). Merge into
   `aiter/aiter/configs/model_configs/qwen3_5_397b_fp4_tuned_fmoe.csv`, then `rm -f /tmp/aiter_configs/tuned_fmoe.csv`.
   (Re-generate with `scripts/tune_513.sh`.)
3. **`scripts/build_mxfp4_shared_shard.py`** — re-quantize the shared expert with the aiter convention
   (`get_torch_quant(per_1x32)` → fp4x2 + e8m0) so it matches the kernel; produces the mxfp4 shared shard.
4. **`scripts/build_model.py`** — assemble the FSE-ready model dir: AMD base shards + mxfp4 shared shard +
   merged index + config edit (un-exclude `shared_expert` proj so it's mxfp4 → FSE-fusable; keep
   self_attn / linear_attn excluded = bf16, the best-accuracy decode config).

## Reproduce
```bash
# 0. apply the loader patch to a stock sglang v0.5.12 checkout
cd /sgl-workspace/sglang-v0.5.12 && git apply /path/to/patches/qwen3_5_fse_skip_patch.diff

# 1. tune the 513/11 kernel config (decode small M) and merge into the aiter config
bash scripts/tune_513.sh
#   then append the winners (configs/qwen3_5_397b_fp4_fmoe_513.csv) to
#   aiter/.../model_configs/qwen3_5_397b_fp4_tuned_fmoe.csv  &&  rm -f /tmp/aiter_configs/tuned_fmoe.csv

# 2. build the mxfp4 shared shard from the AMD base bf16 shared experts
python scripts/build_mxfp4_shared_shard.py <AMD_MXFP4_BASE> /tmp/shexp_mxfp4.safetensors

# 3. assemble the FSE-ready model dir
python scripts/build_model.py <AMD_MXFP4_BASE> /tmp/shexp_mxfp4.safetensors <OUT_MODEL_DIR>

# 4. serve with FSE ON (default) + allreduce-fusion
MODEL=<OUT_MODEL_DIR> bash scripts/launch_strict_arf.sh
#   (FSE on = default; pass --disable-shared-experts-fusion to turn it off)
```

## Key findings
- **FSE is lossless** (gsm8k 0.9727 == AMD base) and a clean **+2.6~13.5%** throughput win (low/mid conc largest).
- **mxfp4 FSE benefit (+4~5% high conc) < fp8 FSE (+8~11%)** — structural: FSE mainly saves the standalone
  shared-expert dense GEMM, which scales with weight bytes; mxfp4 shared (4-bit) is half of fp8 (8-bit), so
  folding saves ~half. comm is a bandwidth wall (~3%) at high conc. Not a flaw — a consequence of mxfp4 being lean.
- **self_attn / linear_attn are kept bf16** here (decode-neutral vs w4a4 and slightly better accuracy:
  0.9727 vs 0.9712). w4a4 attention is a prefill optimization (+3.5~6% prefill), decode-neutral.
- A standalone mxfp4 shared expert is actually *slower* than bf16 (a4w4 dense is overhead-bound at small M);
  it is only worth quantizing **when fused**.

See `results/results.md` for full tables.

## Files
```
patches/qwen3_5_fse_skip_patch.diff      loader skip-patch (the core code change)
configs/qwen3_5_397b_fp4_fmoe_513.csv    tuned 513/11 small-M kernel rows
scripts/build_mxfp4_shared_shard.py      re-quantize shared expert (aiter convention)
scripts/build_model.py                   assemble FSE-ready model dir
scripts/tune_513.sh                      regenerate the 513/11 kernel config
scripts/launch_strict_arf.sh             serve (strict vLLM-aligned + allreduce-fusion)
scripts/launch_strict_any.sh             serve (strict, no allreduce-fusion)
results/results.md                       correctness + performance tables
```
