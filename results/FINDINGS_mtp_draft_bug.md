# MTP draft shared-expert loading bug (sglang) — findings

## Symptom
FSE+MTP slightly slower than AMD base+MTP (~3-7%); FSE+MTP TP2 conc1 pathological (58 tok/s vs base 132).

## Root cause (confirmed)
qwen3_5_mtp.py::Qwen3_5ForCausalLMMTP.load_weights reimplements weight loading but
OMITS the shared_expert -> experts.{N} fusion remap that the main loader
(qwen3_5.py::Qwen3_5MoeForConditionalGeneration.load_weights) has.
=> when shared-expert fusion is ON (the FSE/fused config), the draft MoE builds a
   fused slot experts.{N} but the loader never fills it; the draft shared expert
   weights hit "Parameter ...shared_expert... not found in params_dict, skip loading"
   (6 such lines in FSE log; 0 in base log).
=> draft runs with an UNINITIALIZED shared expert -> lower accept length
   (FSE ~2.9 vs base ~3.3); at TP2/batch~1 the draft collapses (accept->1.0).
Quantization (mxfp4 vs bf16 of the mtp shared) is a RED HERRING; in both FSE and
base the mtp shared is simply not loaded into the fused draft.

## Why base is unaffected
base runs with --disable-shared-experts-fusion -> draft shared expert is a separate
module with a standalone param -> loads normally -> accept ~3.3.

## Fix (for upstream / future)
In qwen3_5_mtp.py load_weights, mirror the 3 pieces from the main loader:
  1. expert_params_mapping num_experts -> num_experts + num_fused_shared_experts when fusion on
  2. remap "mlp.shared_expert." -> f"mlp.experts.{num_experts}." when fusion on
  3. add the `elif enable_shared_expert_fusion` branch that loads gate/up/down into
     experts.w13_weight/w2_weight with expert_id=num_experts (512)
  Note: fusion attrs live on Qwen3_5MoeForConditionalGeneration, not on the draft;s
  inner Qwen3_5ForCausalLM -> need to plumb the flag (e.g. _use_aiter and not
  _disable_shared_experts_fusion()).

## Failed experiments (for the record)
- FSE2 rebuild (mtp shared kept bf16, excluded): garbage output. Because the draft
  still drops the shared expert AND the bf16/excluded combo mismatches the fused slot.
  => model-side rebuild cannot fix this; the fix must be in the draft loader.

## Practical guidance until fixed
- non-MTP: use FSE (beats base everywhere).
- MTP: low concurrency only; current FSE+MTP ~3-7% behind base+MTP purely due to this
  bug; disable MTP for concurrency >~128.
