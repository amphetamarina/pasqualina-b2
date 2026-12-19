#!/usr/bin/env python3
"""Recalibrate frozen Track C ModernBERT-base gate on a new Track B checkpoint via
split conformal risk control (Angelopoulos et al., 2022) at alpha=0.04."""

import argparse
import json
import math
import pathlib
import unicodedata

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def norm_strict(s: str) -> str:
    return unicodedata.normalize("NFC", s).strip()


@torch.inference_mode()
def predict_probs(model, tokenizer, texts: list[str], batch_size: int = 256) -> np.ndarray:
    model.eval()
    probs = []
    for i in range(0, len(texts), batch_size):
        inp = tokenizer(texts[i : i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        p1 = torch.softmax(model(**inp).logits.float(), dim=-1)[:, 1].cpu().numpy()
        probs.append(p1)
    return np.concatenate(probs) if probs else np.zeros(0, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate_model_dir", required=True)
    ap.add_argument("--base_gate_summary", required=True)
    ap.add_argument("--val_jsonl", required=True)
    ap.add_argument("--cal_jsonl", required=True)
    ap.add_argument("--track_b_cal_preds_jsonl", required=True)
    ap.add_argument("--out_summary_json", required=True)
    ap.add_argument("--alpha", type=float, default=0.04)
    args = ap.parse_args()

    base_sum = json.loads(pathlib.Path(args.base_gate_summary).read_text(encoding="utf-8"))
    val_rows = load_jsonl(pathlib.Path(args.val_jsonl))
    cal_rows = load_jsonl(pathlib.Path(args.cal_jsonl))
    b_preds = load_jsonl(pathlib.Path(args.track_b_cal_preds_jsonl))
    assert len(b_preds) == len(cal_rows)

    tok = AutoTokenizer.from_pretrained(args.gate_model_dir)
    mod = AutoModelForSequenceClassification.from_pretrained(args.gate_model_dir, torch_dtype=torch.bfloat16).cuda().eval()

    cal_probs = predict_probs(mod, tok, [r["x"] for r in cal_rows])
    val_probs = predict_probs(mod, tok, [r["text"] for r in val_rows])
    val_labels = np.array([int(r["label"]) for r in val_rows])
    track_b_edited = np.array([1 if norm_strict(r["pred"]) != norm_strict(r["x"]) else 0 for r in b_preds], dtype=np.int32)

    n = len(cal_probs)
    q_idx = min(n - 1, math.ceil((n + 1) * (1.0 - args.alpha)) - 1)
    tau_gate_only = float(np.sort(cal_probs)[q_idx]) + 1e-6
    scores_e2e = np.where(track_b_edited > 0, cal_probs, -1.0)
    raw_tau_e2e = float(np.sort(scores_e2e)[q_idx])
    tau_e2e = max(0.0, raw_tau_e2e + 1e-6)

    cal_info = {
        "n_cal": n,
        "alpha": args.alpha,
        "track_b_raw_cal_fpr": round(float(track_b_edited.mean()), 4),
        "tau_conformal_e2e": round(tau_e2e, 6),
        "tau_conformal_gate_only": round(tau_gate_only, 6),
        "e2e_cal_fpr_at_tau_e2e": round(float(((cal_probs >= tau_e2e) & (track_b_edited > 0)).mean()), 4),
        "e2e_cal_fpr_at_0.50": round(float(((cal_probs >= 0.50) & (track_b_edited > 0)).mean()), 4),
        "e2e_cal_fpr_at_tau_gate_only": round(float(((cal_probs >= tau_gate_only) & (track_b_edited > 0)).mean()), 4),
        "cal_routed_to_slm_at_tau_e2e": round(float((cal_probs >= tau_e2e).mean()), 4),
        "cal_routed_to_slm_at_0.50": round(float((cal_probs >= 0.50).mean()), 4),
        "cal_routed_to_slm_at_tau_gate_only": round(float((cal_probs >= tau_gate_only).mean()), 4),
    }

    sweep = []
    for tau in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]:
        preds = (val_probs >= tau).astype(int)
        tp = int(((preds == 1) & (val_labels == 1)).sum())
        fp = int(((preds == 1) & (val_labels == 0)).sum())
        fn = int(((preds == 0) & (val_labels == 1)).sum())
        tn = int(((preds == 0) & (val_labels == 0)).sum())
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f05 = (1.25 * p * r) / max(0.25 * p + r, 1e-9)
        sweep.append({
            "tau": tau,
            "val_precision": round(p, 4),
            "val_recall": round(r, 4),
            "val_f05": round(f05, 4),
            "val_clean_fpr": round(fp / max(fp + tn, 1), 4),
            "cal_clean_routed_rate": round(float((cal_probs >= tau).mean()), 4),
            "cal_e2e_fpr": round(float(((cal_probs >= tau) & (track_b_edited > 0)).mean()), 4),
        })

    out = {
        **base_sum,
        "conformal_calibration": cal_info,
        "threshold_sweep": sweep,
    }
    pathlib.Path(args.out_summary_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[RecalibrateGate] DONE:", json.dumps(cal_info, indent=2), flush=True)


if __name__ == "__main__":
    main()
