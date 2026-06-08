#!/usr/bin/env bash
# Tune mxfp4 a4w4 fused-MoE for TP=2 shapes (per-rank inter_dim=512 = moe_inter 1024/2).
# Missing rows cause lookup miss -> fallback kernel -> garbage at small M (decode).
# Two shapes: FSE-on (expert=513,topk=11) and base/FSE-off (expert=512,topk=10).
# Runs all (shape,M) combos in PARALLEL, one per GPU.
set -u
AITER=/sgl-workspace/aiter
TUNE=$AITER/csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py
ACTIVE=$AITER/aiter/configs/model_configs/qwen3_5_397b_fp4_tuned_fmoe.csv
HDR="token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,q_dtype_w,q_type,use_g1u1,doweight_stage1"
OUT=/tmp/tp2_tune; mkdir -p "$OUT"
gpu=0
pids=()
for spec in "513 11" "512 10"; do
  read -r e t <<< "$spec"
  sk="${e}_${t}"
  for M in 1 2 4 8; do
    ROW="4096,512,${e},${t},ActivationType.Silu,torch.bfloat16,torch.float4_e2m1fn_x2,torch.float4_e2m1fn_x2,QuantType.per_1x32,1,0"
    printf '%s\n%s,%s\n' "$HDR" "$M" "$ROW" > "$OUT/ut_${sk}_${M}.csv"
    cp "$ACTIVE" "$OUT/q_${sk}_${M}.csv"
    echo "[launch] gpu=$gpu shape=${sk} M=$M"
    HIP_VISIBLE_DEVICES=$gpu PYTHONPATH=$AITER AITER_CONFIG_FMOE="$OUT/q_${sk}_${M}.csv" \
      /opt/venv/bin/python "$TUNE" -i "$OUT/ut_${sk}_${M}.csv" -o "$OUT/q_${sk}_${M}.csv" \
      -o2 "$OUT/prof_${sk}_${M}.csv" --all --mp 1 --timeout 60 \
      > "$OUT/log_${sk}_${M}.txt" 2>&1 &
    pids+=($!)
    gpu=$((gpu+1))
  done
done
echo "[info] launched ${#pids[@]} tuning jobs on gpus 0-$((gpu-1)); waiting..."
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
echo "[done] jobs finished (non-zero exits: $fail)"
echo "=== winners (new inter_dim=512 rows per shape/M) ==="
for spec in "513 11" "512 10"; do
  read -r e t <<< "$spec"; sk="${e}_${t}"
  for M in 1 2 4 8; do
    # new rows = rows in q that were not in ACTIVE (inter_dim=512 winners)
    grep -E ",512,${e},${t}," "$OUT/q_${sk}_${M}.csv" 2>/dev/null | grep -E "^[0-9]+,${M},4096,512,"
  done
done
echo "ALL_DONE"
