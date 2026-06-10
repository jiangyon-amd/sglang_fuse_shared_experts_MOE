# FP8 + MTP (EAGLE steps3 topk1 draft4), TP4, random 1k/1k, CLEAN sglang
# Q: does fp8 MTP have the same draft shared-expert-not-loaded bug? + FSE on vs off

## 1) BUG present in fp8 too: YES
fp8 + MTP + FSE-on  -> 24x "shared_expert ... not found in params_dict, skip loading"
                       (mxfp4 was 6x; fp8 more due to weight_scale). Same structural
                       cause: draft loader (qwen3_5_mtp.py) lacks shared->experts.N remap.
fp8 + MTP + FSE-off -> 0 warnings (shared expert loads as separate module).

## 2) Correctness
FSE-on : CORRECT (coherent on varied prompts).         accept ~2.0
FSE-off: BROKEN (degenerate "!!!!!" output) -- a SEPARATE bug: fp8+MTP+no-fusion
         breaks generation in this sglang. accept ~1.2 (meaningless, output garbage).

## 3) Output throughput (tok/s) -- FSE-on only (off is broken)
conc:    1      4      16     32     64
FSE-on:  66.7   216.9  709.0  1176.1 1608.2     (accept ~2.0)
FSE-off: 63.3   214.8  670.0  1090.6 1431.2     (GARBAGE OUTPUT - invalid)

## Conclusions
- The draft shared-expert-not-loaded-under-fusion bug is quant-agnostic: hits mxfp4 AND fp8.
- fp8 draft acceptance (~2.0) is worse than mxfp4 (~2.9) under FSE-on; MTP benefit for fp8 is modest.
- For fp8+MTP you cannot use FSE-off (broken). For mxfp4+MTP FSE-off works (base accept ~3.3).
- Net: fp8+MTP only usable with FSE-on, and even then MTP helps little (accept ~2.0).
