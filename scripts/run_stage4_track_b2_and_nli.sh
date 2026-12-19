#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

echo "[$(date -u +%H:%M:%S)] Waiting for zero_shot_14b_fp8/.DONE if still running..."
while [ ! -f /content/pasq/eval_preds/zero_shot_14b_fp8/.DONE ]; do
  sleep 15
done
echo "[$(date -u +%H:%M:%S)] zero_shot_14b_fp8/.DONE detected!"

echo "[$(date -u +%H:%M:%S)] Step 4A: Mining strictly leak-free ON-POLICY preference triplets from Track A SFT..."
if [ ! -f /content/pasq/data/final/.ONPOLICY_MINED ]; then
  unset PYTORCH_CUDA_ALLOC_CONF
  python3 /content/pasq/scripts/06b_mine_onpolicy_dpo.py \
    --track_a_merged /content/pasq/models/track_a_sft_4b_merged \
    --train_pools_dir /content/pasq/data/processed/train_pools \
    --eval_dir /content/pasq/data/processed/eval \
    --dpo_offpolicy_jsonl /content/pasq/data/final/dpo_train.jsonl \
    --synth_val_jsonl /content/pasq/data/final/synth_val.jsonl \
    --out_train_jsonl /content/pasq/data/final/dpo_onpolicy_train.jsonl \
    --out_val_jsonl /content/pasq/data/final/dpo_onpolicy_val.jsonl \
    --out_audit_json /content/pasq/data/final/onpolicy_audit.json \
    --seed 42
  touch /content/pasq/data/final/.ONPOLICY_MINED
fi

echo "[$(date -u +%H:%M:%S)] Step 4B: Training Track B2 (On-Policy Minimal-Edit DPO+SFT: w=[1.0, 0.25], beta=0.2, lr=2e-6)..."
if [ ! -f /content/pasq/models/track_b2_onpolicy_dpo_4b/.DONE ]; then
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  python3 /content/pasq/scripts/06_train_track_b_dpo.py \
    --sft_merged_model /content/pasq/models/track_a_sft_4b_merged \
    --train_jsonl /content/pasq/data/final/dpo_onpolicy_train.jsonl \
    --val_jsonl /content/pasq/data/final/dpo_onpolicy_val.jsonl \
    --out_dir /content/pasq/models/track_b2_onpolicy_dpo_4b \
    --merged_dir /content/pasq/models/track_b2_onpolicy_dpo_4b_merged \
    --loss_type sigmoid sft --loss_weights 1.0 0.25 --beta 0.2 \
    --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
    --lr 2e-6 --epochs 1.0 --per_device_batch 2 --grad_accum 16 --max_length 320 --seed 42
  touch /content/pasq/models/track_b2_onpolicy_dpo_4b/.DONE
fi

echo "[$(date -u +%H:%M:%S)] Step 4C: Full eval + clean_ame_cal + batch-1 latency for Track B2 On-Policy DPO+SFT..."
if [ ! -f /content/pasq/eval_preds/track_b2_onpolicy_dpo_4b/.DONE ]; then
  unset PYTORCH_CUDA_ALLOC_CONF
  python3 /content/pasq/scripts/08_run_inference_and_latency.py \
    --model /content/pasq/models/track_b2_onpolicy_dpo_4b_merged \
    --tag track_b2_onpolicy_dpo_4b \
    --eval_dir /content/pasq/data/processed/eval \
    --out_dir /content/pasq/eval_preds \
    --include_cal \
    --max_model_len 1536 --gpu_memory_utilization 0.90 --n_latency_reqs 500
  touch /content/pasq/eval_preds/track_b2_onpolicy_dpo_4b/.DONE
fi

echo "[$(date -u +%H:%M:%S)] Step 4D: Recalibrate Track C ModernBERT gate for Track B2 (alpha=0.04)..."
python3 /content/pasq/scripts/07b_recalibrate_gate.py \
  --gate_model_dir /content/pasq/models/track_c_gate_modernbert/model \
  --base_gate_summary /content/pasq/models/track_c_gate_modernbert/gate_summary.json \
  --val_jsonl /content/pasq/data/final/gate_val.jsonl \
  --cal_jsonl /content/pasq/data/processed/eval/clean_ame_cal.jsonl \
  --track_b_cal_preds_jsonl /content/pasq/eval_preds/track_b2_onpolicy_dpo_4b/clean_ame_cal.preds.jsonl \
  --out_summary_json /content/pasq/models/track_c_gate_modernbert/gate_summary_b2.json \
  --alpha 0.04

echo "[$(date -u +%H:%M:%S)] Step 4E: Apply Track C gate (both B1 & B2) + Bidirectional DeBERTa-v3 NLI across ALL 8 models..."
# First apply Track C to Track B1 (off-policy) so we have gated B1 predictions
python3 - << 'PYEOF'
import pathlib
from importlib.machinery import SourceFileLoader
mod = SourceFileLoader("s08b", "/content/pasq/scripts/08b_score_nli_and_gate_gpu.py").load_module()
mod.run_track_c_gating(
    preds_root=pathlib.Path("/content/pasq/eval_preds"),
    track_b_tag="track_b_dpo_4b",
    gate_model_dir=pathlib.Path("/content/pasq/models/track_c_gate_modernbert/model"),
    gate_summary_json=pathlib.Path("/content/pasq/models/track_c_gate_modernbert/gate_summary.json"),
    out_tag="track_c_gated_b1_4b",
)
PYEOF

# Now apply Track C to Track B2 (on-policy) + score NLI for ALL 8 models
python3 /content/pasq/scripts/08b_score_nli_and_gate_gpu.py \
  --preds_root /content/pasq/eval_preds \
  --tags zero_shot_4b zero_shot_14b_fp8 zero_shot_30b_a3b track_a_sft_4b track_b_dpo_4b track_b2_onpolicy_dpo_4b track_c_gated_b1_4b \
  --track_b_tag track_b2_onpolicy_dpo_4b \
  --gate_model_dir /content/pasq/models/track_c_gate_modernbert/model \
  --gate_summary_json /content/pasq/models/track_c_gate_modernbert/gate_summary_b2.json \
  --track_c_tag track_c_gated_4b \
  --nli_model MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli

touch /content/pasq/.STAGE4_ALL_DONE
echo "[$(date -u +%H:%M:%S)] ALL STAGE 4 COMPLETE!"
