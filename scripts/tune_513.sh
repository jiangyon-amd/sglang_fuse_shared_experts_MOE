#!/usr/bin/env bash
# Tune the mxfp4 a4w4 fused-MoE kernel for the FSE shape: expert=513, topk=11
# (512 routed + 1 shared) at small decode batch sizes. WITHOUT these rows the
# 513/11 lookup misses -> fallback kernel -> GARBAGE at M=1..8 (decode).
#
# IMPORTANT: tune ONE shape per invocation (multi-shape --all HANGS in setup).
# The tuner prints "Tuning not Finished" (many candidate kernels crash for 513),
# but the winner IS written to the -o2 profile csv; take the min-'us' row.
#
# Per-rank shape: model_dim=4096, inter_dim=256 (=moe_inter 1024 / TP4), expert=513, topk=11.
set -u
AITER=/sgl-workspace/aiter
TUNE=$AITER/csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py
HDR="token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,q_dtype_w,q_type,use_g1u1,doweight_stage1"
ROW="4096,256,513,11,ActivationType.Silu,torch.bfloat16,torch.float4_e2m1fn_x2,torch.float4_e2m1fn_x2,QuantType.per_1x32,1,0"
OUT=/tmp/fse_513_profiles; mkdir -p $OUT
for M in 1 2 4 8; do                 # decode-critical small M (M>=16 already ok via fallback)
  printf '%s\n%s,%s\n' "$HDR" "$M" "$ROW" > /tmp/ut_$M.csv
  cp $AITER/aiter/configs/model_configs/qwen3_5_397b_fp4_tuned_fmoe.csv /tmp/q_$M.csv
  echo "=== tuning M=$M ==="
  HIP_VISIBLE_DEVICES=0 PYTHONPATH=$AITER AITER_CONFIG_FMOE=/tmp/q_$M.csv \
    /opt/venv/bin/python $TUNE -i /tmp/ut_$M.csv -o /tmp/q_$M.csv -o2 $OUT/prof_$M.csv \
    --all --mp 1 --timeout 60 2>&1 | grep -E "Tuning result for" | tail -1
done
echo "winners are in $OUT/prof_*.csv (min-us row per M); merge into qwen3_5_397b_fp4_tuned_fmoe.csv"
echo "then: rm -f /tmp/aiter_configs/tuned_fmoe.csv   # clear stale merged cache"
