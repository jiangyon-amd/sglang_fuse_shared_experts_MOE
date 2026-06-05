# self_attn & linear_attn — implementation review (Qwen3.5-397B-A17B)

sglang v0.5.12, `python/sglang/srt/models/qwen3_5.py`. 60 layers = **15 full-attention** (`self_attn`,
every 4th layer) + **45 linear-attention** (`linear_attn`, GatedDeltaNet). Extracted verbatim here for review:
- `qwen3_5_gated_delta_net.linear_attn.py` — `Qwen3_5GatedDeltaNet` (src lines 113–525)
- `qwen3_5_attention_decoder.self_attn.py` — `Qwen3_5AttentionDecoderLayer` (src lines 660–934)

## 1) self_attn — `Qwen3_5AttentionDecoderLayer`
- Shape: 32 q-heads / 2 kv-heads / head_dim 256; `attn_output_gate=True` (q carries an extra gate half);
  partial rotary; GQA.
- Modules: `qkv_proj` (**fused** QKVParallelLinear, q*2 for gate), `o_proj` (RowParallelLinear),
  `q_norm`/`k_norm` (GemmaRMSNorm), `rotary_emb`, `attn = RadixAttention` (paged-KV core).
- Forward: `qkv_proj → split(q,gate,k,v) → qk_norm → rope → RadixAttention(paged KV) → sigmoid(gate)*out → o_proj`.
- Quantization (per model config `exclude`): qkv_proj/o_proj follow quant scheme —
  **w4a4-sa model = mxfp4** (Triton `gemm_afp4wfp4` + `dynamic_mxfp4_quant`); **AMD base = bf16** (excluded).
- KV cache: `RadixAttention`, **bf16** (`--kv-cache-dtype auto`).

## 2) linear_attn — `Qwen3_5GatedDeltaNet`
- Gated-Delta-Net (Mamba2-style). Heads: `linear_num_{value,key}_heads`, head_{k,v}_dim, conv kernel.
- Modules: `conv1d` (depthwise causal conv, **bf16**), `in_proj_qkvz` (**fused** q/k/v/z proj, quantized),
  `in_proj_ba` (b/a gates, **bf16**), `A_log`/`dt_bias` (fp32 recurrence params),
  `attn = RadixLinearAttention` (recurrence core).
- Core kernel: `fused_recurrent_gated_delta` (decode) / `chunk_gated_delta` (prefill), Triton.
- **No KV cache** — carries a recurrent (mamba) state instead.
- Quantization: `in_proj_qkvz` quantized (mxfp4/fp8); `in_proj_a/b` + `conv1d` bf16. AMD base = all bf16.

## 3) Review findings & optimization opportunities
**Already fused (no headroom):**
- qkv_proj fused ✓ · in_proj_qkvz fused ✓ · attn cores fused (RadixAttention / RadixLinearAttention) ✓
- o_proj output all-reduce fused via `--enable-aiter-allreduce-fusion` ✓

**Unused fusion:**
- `--enable-fused-qk-norm-rope` (fuse q_norm+k_norm+rope into one kernel). Small (~1%, rope=0.4% / qk-norm a
  slice of norm 4% in the decode profile) and may conflict with `attn_output_gate` (q split into q+gate). Low priority.
- No FSE-equivalent big fusion exists for attention (no shared/routed structure).

**Biggest decode lever — KV cache (self_attn only):**
- decode is a KV-bandwidth wall; bf16 KV → **fp8 KV** (`--kv-cache-dtype fp8_e4m3`) halves KV read bytes.
- BUT sglang's default fp8-KV path dequants fp8→bf16 (wasteful); need an **fp8-native** attention kernel
  (aiter `pa_decode_gluon`, ~2.28x vs bf16) to actually realize it. Independent of weight quant.
- linear_attn has no KV cache (recurrent state) → not affected; its lever is the recurrence kernel.

**Weight quantization (w4a4 mxfp4 vs bf16) — measured:**
- decode: **w4a4 ≈ bf16** (proj precision ~irrelevant; KV-core dominates).
- prefill: **w4a4 +3.5~6%** (compute-bound, 4-bit proj helps).
- accuracy: w4a4 attn gsm8k **0.9712** vs bf16 **0.9727** (tiny loss).
- ⇒ **bf16 attn = best for decode (faster-equal + more accurate); w4a4 attn = prefill optimization.**
- Standalone mxfp4 dense GEMM is overhead-bound at small M (decode) — quantizing attn doesn't speed decode.

**linear_attn recurrence (45/60 layers):**
- The `fused_recurrent_gated_delta` decode kernel is the real linear_attn lever (memory-bound recurrence).
  Prior work: Gluon/GEAK rewrites reached ~1.02x over production Triton — small headroom.

## Optimization priority (decode)
1. **fp8 KV cache + fp8-native pa_decode** (self_attn) — biggest decode lever, long-context especially. Needs kernel wiring.
2. linear_attn recurrence kernel — 45/60 layers but already near-optimal (~1.02x).
3. fused-qk-norm-rope — marginal (~1%), compatibility risk with attn_output_gate.
4. w4a4 attn — prefill-only; keep bf16 for decode/accuracy.
