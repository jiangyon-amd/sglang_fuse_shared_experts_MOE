# fp8 + MTP + FSE-off garbage bug (sglang) -- investigation

## Repro (PRISTINE official sglang, qwen3_5.py git-checked-out, no local patches)
isolation matrix (fp8 model, TP4, greedy, varied prompts):
  fp8  FSE-off  NO-MTP  -> CORRECT
  fp8  FSE-on   MTP     -> CORRECT (accept ~2.0-2.6)
  fp8  FSE-off  MTP     -> GARBAGE ("!!!!" after first token), accept ~1.0
=> bug requires ALL THREE: fp8 + MTP(EAGLE/NEXTN) + --disable-shared-experts-fusion.
   Reproduces on stock sglang 0.5.12 (git bd7fea074); NOT caused by our local tree.

## Why InferenceX (MI355X SGLang FP8 MTP) is fine
InferenceX runs fp8 MTP with shared-expert fusion ON (sglang default with aiter).
We confirmed fp8 + MTP + FSE-on is correct. The bug only appears if you EXPLICITLY
pass --disable-shared-experts-fusion together with MTP on the fp8 model.

## Contrast with mxfp4
mxfp4 base (shared=bf16) + MTP + FSE-off  -> WORKS (accept ~3.3).
fp8        (shared=fp8)  + MTP + FSE-off  -> BROKEN.
=> specific to the fp8 (quantized) shared expert in the DRAFT/verify path when NOT fused.
   Output (not just draft) degenerates => the spec-decode target verification path
   for fp8 separate-shared is producing wrong tokens (deeper sglang bug; exact fix TBD).

## Practical guidance
- fp8 + MTP: use FSE ON (default). Do NOT pass --disable-shared-experts-fusion.
- The earlier "fp8 FSE on vs off under MTP" comparison is moot: FSE-off is broken.
  Use non-MTP for a clean fp8 FSE on/off throughput comparison (both correct).
