#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[$(date -u +%H:%M:%S)] Step 3A: Track B Multi-Loss DPO+SFT (Qwen3-4B Track A merged -> LoRA DPO, 17.7k triplets)..."
if [ ! -f /content/pasq/models/track_b_dpo_4b/.DONE ]; then
  python3 /content/pasq/scripts/06_train_track_b_dpo.py \
    --sft_merged_model /content/pasq/models/track_a_sft_4b_merged \
    --train_jsonl /content/pasq/data/final/dpo_train.jsonl \
    --val_jsonl /content/pasq/data/final/synth_val.jsonl \
    --out_dir /content/pasq/models/track_b_dpo_4b \
    --merged_dir /content/pasq/models/track_b_dpo_4b_merged \
    --loss_type sigmoid sft --loss_weights 1.0 1.0 --beta 0.1 \
    --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
    --lr 5e-6 --epochs 1.0 --per_device_batch 2 --grad_accum 16 --max_length 320 --seed 42
  touch /content/pasq/models/track_b_dpo_4b/.DONE
fi

echo "[$(date -u +%H:%M:%S)] Step 3B: Full eval + batch-1 latency + clean_ame_cal for Track B DPO+SFT 4B..."
if [ ! -f /content/pasq/eval_preds/track_b_dpo_4b/.DONE ]; then
  python3 /content/pasq/scripts/08_run_inference_and_latency.py \
    --model /content/pasq/models/track_b_dpo_4b_merged \
    --tag track_b_dpo_4b \
    --eval_dir /content/pasq/data/processed/eval \
    --out_dir /content/pasq/eval_preds \
    --include_cal \
    --max_model_len 1536 --gpu_memory_utilization 0.90 --n_latency_reqs 500
  touch /content/pasq/eval_preds/track_b_dpo_4b/.DONE
fi

echo "[$(date -u +%H:%M:%S)] Step 3C: Track C ModernBERT-base Gate + Split Conformal Calibration (alpha=0.04)..."
if [ ! -f /content/pasq/models/track_c_gate_modernbert/.DONE ]; then
  python3 /content/pasq/scripts/07_train_track_c_gate.py \
    --model answerdotai/ModernBERT-base \
    --train_jsonl /content/pasq/data/final/gate_train.jsonl \
    --val_jsonl /content/pasq/data/final/gate_val.jsonl \
    --cal_jsonl /content/pasq/data/processed/eval/clean_ame_cal.jsonl \
    --track_b_cal_preds_jsonl /content/pasq/eval_preds/track_b_dpo_4b/clean_ame_cal.preds.jsonl \
    --out_dir /content/pasq/models/track_c_gate_modernbert \
    --lr 3e-5 --epochs 3.0 --batch_size 64 --alpha 0.04 --seed 42
  touch /content/pasq/models/track_c_gate_modernbert/.DONE
fi

echo "[$(date -u +%H:%M:%S)] Step 3D: Zero-shot eval + batch-1 latency for Qwen3-14B-FP8 (strongest L4 zero-shot baseline)..."
if [ ! -f /content/pasq/eval_preds/zero_shot_14b_fp8/.DONE ]; then
  python3 /content/pasq/scripts/08_run_inference_and_latency.py \
    --model Qwen/Qwen3-14B-FP8 \
    --tag zero_shot_14b_fp8 \
    --eval_dir /content/pasq/data/processed/eval \
    --out_dir /content/pasq/eval_preds \
    --zero_shot \
    --max_model_len 1536 --gpu_memory_utilization 0.92 --n_latency_reqs 500
  touch /content/pasq/eval_preds/zero_shot_14b_fp8/.DONE
fi

echo "[$(date -u +%H:%M:%S)] Step 3E: Apply Track C Gate + Bidirectional DeBERTa-v3 NLI Semantic Scoring across all 6 models..."
if [ ! -f /content/pasq/eval_preds/.NLI_AND_GATE_DONE ]; then
  python3 /content/pasq/scripts/08b_score_nli_and_gate_gpu.py \
    --preds_root /content/pasq/eval_preds \
    --tags zero_shot_4b zero_shot_14b_fp8 zero_shot_30b_a3b track_a_sft_4b track_b_dpo_4b \
    --track_b_tag track_b_dpo_4b \
    --gate_model_dir /content/pasq/models/track_c_gate_modernbert/model \
    --gate_summary_json /content/pasq/models/track_c_gate_modernbert/gate_summary.json \
    --track_c_tag track_c_gated_4b \
    --nli_model MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
  touch /content/pasq/eval_preds/.NLI_AND_GATE_DONE
fi

touch /content/pasq/.STAGE3_ALL_DONE
echo "[$(date -u +%H:%M:%S)] ALL STAGE 3 (TRACK B + TRACK C + 14B BASELINE + NLI) COMPLETE!"
