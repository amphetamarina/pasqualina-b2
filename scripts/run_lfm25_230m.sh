#!/usr/bin/env bash
set -euo pipefail

# End-to-end Path A (research-only) Colab pipeline for LiquidAI/LFM2.5-230M.
# Runs only the proven winning recipe from the 4B study:
#   Smoke test -> Zero-shot -> Track A SFT -> On-policy mining -> Track B2 DPO+SFT -> NLI
# Skips Track B1 (offline DPO hurt Clean FPR on 4B) and Track C (ModernBERT-base 149M
# is nearly as large as LFM2.5-230M itself).

export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PASQ_ROOT="${PASQ_ROOT:-/content/pasq}"
BASE_MODEL="${BASE_MODEL:-LiquidAI/LFM2.5-230M}"
FULL_FT="${FULL_FT:-1}"                   # 1 = full fine-tuning (recommended), 0 = LoRA (all-linear)
USE_FP16="${USE_FP16:-0}"                 # 1 = fp16 (Colab T4 fallback), 0 = bf16 (L4/A100)
LORA_TARGETS="${LORA_TARGETS:-all-linear}"
SFT_LR="${SFT_LR:-2e-5}"
SFT_EPOCHS="${SFT_EPOCHS:-2.0}"
SFT_BS="${SFT_BS:-32}"
SFT_GRAD_ACCUM="${SFT_GRAD_ACCUM:-1}"
DPO_LR="${DPO_LR:-2e-6}"
DPO_EPOCHS="${DPO_EPOCHS:-1.0}"
DPO_BS="${DPO_BS:-8}"
DPO_GRAD_ACCUM="${DPO_GRAD_ACCUM:-4}"
DPO_PADDING_SIDE="${DPO_PADDING_SIDE:-left}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"

MODE_ARGS=()
if [ "$FULL_FT" = "1" ]; then
  MODE_ARGS+=(--full_ft)
else
  MODE_ARGS+=(--lora_targets "$LORA_TARGETS" --lora_r 32 --lora_alpha 64 --lora_dropout 0.05)
fi

DTYPE_ARGS=()
VLLM_DTYPE="auto"
if [ "$USE_FP16" = "1" ]; then
  DTYPE_ARGS+=(--fp16)
  VLLM_DTYPE="float16"
fi

# Step 0: Fail fast if Path A datasets are missing
for f in \
  "$PASQ_ROOT/data/final/sft_train.jsonl" \
  "$PASQ_ROOT/data/final/dpo_train.jsonl" \
  "$PASQ_ROOT/data/final/synth_val.jsonl" \
  "$PASQ_ROOT/data/processed/train_pools/wi_train_ame.jsonl" \
  "$PASQ_ROOT/data/processed/train_pools/fce_train_ame.jsonl" \
  "$PASQ_ROOT/data/processed/train_pools/clean_ame_seeds_train.jsonl" \
  "$PASQ_ROOT/data/processed/eval/conll2014_test.jsonl" \
  "$PASQ_ROOT/data/processed/eval/wi_dev.jsonl" \
  "$PASQ_ROOT/data/processed/eval/fce_pt_test.jsonl" \
  "$PASQ_ROOT/data/processed/eval/pt_en_calque_test.jsonl" \
  "$PASQ_ROOT/data/processed/eval/clean_ame_fpr_test.jsonl" \
  "$PASQ_ROOT/data/processed/eval/clean_ame_cal.jsonl"; do
  if [ ! -f "$f" ]; then
    echo "ERROR: Missing required dataset file: $f" >&2
    echo "Restore data/processed and data/final from Google Drive, or rebuild with 01_prepare_corpora.py -> 03_synthesize_data.py -> 04_filter_dataset.py." >&2
    exit 1
  fi
done

echo "[$(date -u +%H:%M:%S)] Step 1: LFM2.5-230M smoke test (tokens, pad masks, HF + vLLM)..."
if [ ! -f "$PASQ_ROOT/models/.LFM25_SMOKE_OK" ]; then
  unset PYTORCH_CUDA_ALLOC_CONF
  python3 "$PASQ_ROOT/scripts/smoke_test_lfm25.py" \
    --model "$BASE_MODEL" \
    "${DTYPE_ARGS[@]}" \
    --check_vllm \
    --out_json "$PASQ_ROOT/models/lfm25_230m_smoke.json"
  touch "$PASQ_ROOT/models/.LFM25_SMOKE_OK"
fi

echo "[$(date -u +%H:%M:%S)] Step 2: Zero-shot baseline eval (zero_shot_230m)..."
if [ ! -f "$PASQ_ROOT/eval_preds/zero_shot_230m/.DONE" ]; then
  unset PYTORCH_CUDA_ALLOC_CONF
  python3 "$PASQ_ROOT/scripts/08_run_inference_and_latency.py" \
    --model "$BASE_MODEL" \
    --tag zero_shot_230m \
    --eval_dir "$PASQ_ROOT/data/processed/eval" \
    --out_dir "$PASQ_ROOT/eval_preds" \
    --zero_shot \
    --dtype "$VLLM_DTYPE" \
    --repetition_penalty "$REPETITION_PENALTY" \
    --stop_tokens "<|im_end|>" \
    --max_model_len 1536 --gpu_memory_utilization 0.90 --n_latency_reqs 500
  touch "$PASQ_ROOT/eval_preds/zero_shot_230m/.DONE"
fi

echo "[$(date -u +%H:%M:%S)] Step 3A: Track A SFT (track_a_sft_230m)..."
if [ ! -f "$PASQ_ROOT/models/track_a_sft_230m/.DONE" ]; then
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  python3 "$PASQ_ROOT/scripts/05_train_track_a_sft.py" \
    --base_model "$BASE_MODEL" \
    --train_jsonl "$PASQ_ROOT/data/final/sft_train.jsonl" \
    --val_jsonl "$PASQ_ROOT/data/final/synth_val.jsonl" \
    --out_dir "$PASQ_ROOT/models/track_a_sft_230m" \
    --merged_dir "$PASQ_ROOT/models/track_a_sft_230m_merged" \
    "${MODE_ARGS[@]}" \
    "${DTYPE_ARGS[@]}" \
    --eos_token_override "<|im_end|>" \
    --lr "$SFT_LR" --epochs "$SFT_EPOCHS" \
    --per_device_batch "$SFT_BS" --grad_accum "$SFT_GRAD_ACCUM" \
    --max_length 320 --seed 42
  touch "$PASQ_ROOT/models/track_a_sft_230m/.DONE"
fi

echo "[$(date -u +%H:%M:%S)] Step 3B: Full eval + batch-1 latency (track_a_sft_230m)..."
if [ ! -f "$PASQ_ROOT/eval_preds/track_a_sft_230m/.DONE" ]; then
  unset PYTORCH_CUDA_ALLOC_CONF
  python3 "$PASQ_ROOT/scripts/08_run_inference_and_latency.py" \
    --model "$PASQ_ROOT/models/track_a_sft_230m_merged" \
    --tag track_a_sft_230m \
    --eval_dir "$PASQ_ROOT/data/processed/eval" \
    --out_dir "$PASQ_ROOT/eval_preds" \
    --include_cal \
    --dtype "$VLLM_DTYPE" \
    --repetition_penalty "$REPETITION_PENALTY" \
    --stop_tokens "<|im_end|>" \
    --max_model_len 1536 --gpu_memory_utilization 0.90 --n_latency_reqs 500
  touch "$PASQ_ROOT/eval_preds/track_a_sft_230m/.DONE"
fi

echo "[$(date -u +%H:%M:%S)] Step 4A: On-policy mining from 230M Track A..."
if [ ! -f "$PASQ_ROOT/data/final/.ONPOLICY_MINED_230M" ]; then
  unset PYTORCH_CUDA_ALLOC_CONF
  python3 "$PASQ_ROOT/scripts/06b_mine_onpolicy_dpo.py" \
    --track_a_merged "$PASQ_ROOT/models/track_a_sft_230m_merged" \
    --train_pools_dir "$PASQ_ROOT/data/processed/train_pools" \
    --eval_dir "$PASQ_ROOT/data/processed/eval" \
    --dpo_offpolicy_jsonl "$PASQ_ROOT/data/final/dpo_train.jsonl" \
    --synth_val_jsonl "$PASQ_ROOT/data/final/synth_val.jsonl" \
    --out_train_jsonl "$PASQ_ROOT/data/final/dpo_onpolicy_train_230m.jsonl" \
    --out_val_jsonl "$PASQ_ROOT/data/final/dpo_onpolicy_val_230m.jsonl" \
    --out_audit_json "$PASQ_ROOT/data/final/onpolicy_audit_230m.json" \
    --stop_tokens "<|im_end|>" \
    --seed 42
  touch "$PASQ_ROOT/data/final/.ONPOLICY_MINED_230M"
fi

echo "[$(date -u +%H:%M:%S)] Step 4B: Track B2 On-Policy DPO+SFT (track_b2_onpolicy_dpo_230m)..."
if [ ! -f "$PASQ_ROOT/models/track_b2_onpolicy_dpo_230m/.DONE" ]; then
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  DPO_EXTRA_ARGS=()
  if [ "$FULL_FT" = "1" ]; then
    DPO_EXTRA_ARGS+=(--precompute_ref_log_probs --no_grad_ckpt)
  fi
  python3 "$PASQ_ROOT/scripts/06_train_track_b_dpo.py" \
    --sft_merged_model "$PASQ_ROOT/models/track_a_sft_230m_merged" \
    --train_jsonl "$PASQ_ROOT/data/final/dpo_onpolicy_train_230m.jsonl" \
    --val_jsonl "$PASQ_ROOT/data/final/dpo_onpolicy_val_230m.jsonl" \
    --out_dir "$PASQ_ROOT/models/track_b2_onpolicy_dpo_230m" \
    --merged_dir "$PASQ_ROOT/models/track_b2_onpolicy_dpo_230m_merged" \
    "${MODE_ARGS[@]}" \
    "${DTYPE_ARGS[@]}" \
    "${DPO_EXTRA_ARGS[@]}" \
    --loss_type sigmoid sft --loss_weights 1.0 0.25 --beta 0.2 \
    --lr "$DPO_LR" --epochs "$DPO_EPOCHS" \
    --per_device_batch "$DPO_BS" --grad_accum "$DPO_GRAD_ACCUM" \
    --max_length 320 --padding_side "$DPO_PADDING_SIDE" --seed 42
  touch "$PASQ_ROOT/models/track_b2_onpolicy_dpo_230m/.DONE"
fi

echo "[$(date -u +%H:%M:%S)] Step 4C: Full eval + batch-1 latency (track_b2_onpolicy_dpo_230m)..."
if [ ! -f "$PASQ_ROOT/eval_preds/track_b2_onpolicy_dpo_230m/.DONE" ]; then
  unset PYTORCH_CUDA_ALLOC_CONF
  python3 "$PASQ_ROOT/scripts/08_run_inference_and_latency.py" \
    --model "$PASQ_ROOT/models/track_b2_onpolicy_dpo_230m_merged" \
    --tag track_b2_onpolicy_dpo_230m \
    --eval_dir "$PASQ_ROOT/data/processed/eval" \
    --out_dir "$PASQ_ROOT/eval_preds" \
    --include_cal \
    --dtype "$VLLM_DTYPE" \
    --repetition_penalty "$REPETITION_PENALTY" \
    --stop_tokens "<|im_end|>" \
    --max_model_len 1536 --gpu_memory_utilization 0.90 --n_latency_reqs 500
  touch "$PASQ_ROOT/eval_preds/track_b2_onpolicy_dpo_230m/.DONE"
fi

echo "[$(date -u +%H:%M:%S)] Step 5: Bidirectional DeBERTa-v3 NLI semantic scoring (LFM2.5-230M)..."
if [ ! -f "$PASQ_ROOT/eval_preds/.NLI_230M_DONE" ]; then
  python3 "$PASQ_ROOT/scripts/08b_score_nli_and_gate_gpu.py" \
    --preds_root "$PASQ_ROOT/eval_preds" \
    --tags zero_shot_230m track_a_sft_230m track_b2_onpolicy_dpo_230m \
    --nli_model MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli \
    --out_json nli_semantic_scores_230m.json
  touch "$PASQ_ROOT/eval_preds/.NLI_230M_DONE"
fi

echo "[$(date -u +%H:%M:%S)] ALL LFM2.5-230M PATH A STAGES COMPLETE!"
echo "Next, run evaluation & Pareto plots (comparing against saved 4B results):"
echo "  python3 $PASQ_ROOT/scripts/09_evaluate_all.py \\"
echo "    --data_dir $PASQ_ROOT/data \\"
echo "    --preds_root $PASQ_ROOT/eval_preds \\"
echo "    --nli_json $PASQ_ROOT/eval_preds/nli_semantic_scores_230m.json \\"
echo "    --baseline_metrics_json $PASQ_ROOT/reports/final/pareto_metrics.json \\"
echo "    --out_dir $PASQ_ROOT/reports/lfm25_230m \\"
echo "    --tags zero_shot_230m track_a_sft_230m track_b2_onpolicy_dpo_230m \\"
echo "    --display_names 'Zero-Shot LFM2.5-230M' 'Track A (230M SFT)' 'Track B2 (230M On-DPO)' \\"
echo "    --primary_slm_tag track_b2_onpolicy_dpo_230m"
