#!/usr/bin/env python3
"""Colab GPU script: Track C Decoupled Detection-Correction Gate Classifier.

Trains `answerdotai/ModernBERT-base` (binary CLEAN=0 vs NEEDS_EDIT=1) on the
document-grouped gate_train / gate_val splits, then calibrates the decision
threshold via split conformal risk control (Angelopoulos et al., 2022) at
alpha=0.04 on the held-out 2,000-sentence `clean_ame_cal.jsonl` paired with
frozen Track B's edit indicator, plus benchmarks batch-1 gate latency on GPU.
"""

import argparse
import json
import math
import pathlib
import time
import unicodedata

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def load_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def norm_strict(s: str) -> str:
    return unicodedata.normalize("NFC", s).strip()


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    preds = (probs >= 0.5).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f05 = (1.25 * prec * rec) / max(0.25 * prec + rec, 1e-9)
    fpr = fp / max(fp + tn, 1)
    acc = (tp + tn) / max(len(labels), 1)
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f05": round(f05, 4),
        "clean_fpr_at_0.5": round(fpr, 4),
    }


@torch.inference_mode()
def predict_probs(model, tokenizer, texts: list[str], batch_size: int = 256, max_length: int = 256) -> np.ndarray:
    model.eval()
    probs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        inp = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to("cuda")
        logits = model(**inp).logits.float()
        p1 = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        probs.append(p1)
    return np.concatenate(probs) if probs else np.zeros(0, dtype=np.float32)


@torch.inference_mode()
def benchmark_gate_latency_ms(model, tokenizer, texts: list[str], n_warmup: int = 30, n_eval: int = 500) -> dict:
    model.eval()
    sample = (texts * ((n_eval // max(len(texts), 1)) + 1))[:n_eval]
    for t in sample[:n_warmup]:
        inp = tokenizer(t, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        _ = model(**inp)
    torch.cuda.synchronize()
    lat_ms = []
    for t in sample:
        t0 = time.perf_counter()
        inp = tokenizer(t, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        _ = model(**inp)
        torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(lat_ms)
    return {
        "n_requests": len(lat_ms),
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


def calibrate_conformal_threshold(
    cal_probs: np.ndarray,
    track_b_edited: np.ndarray | None,
    alpha: float = 0.04,
) -> dict:
    """Split conformal risk control (Angelopoulos et al., 2022).

    End-to-end false positive event on clean sentence i:
      E_i(tau) = 1[p_i >= tau] * 1[TrackB_edited_i]
    Nonconformity score on clean calibration set:
      s_i = p_i if TrackB_edited_i else -1.0  (never causes an end-to-end edit)
    Choose tau = (ceil((n + 1) * (1 - alpha)) / n)-quantile of s_i (plus tiny eps).
    Also compute gate-only conformal threshold (ignoring TrackB_edited_i) for comparison.
    """
    n = len(cal_probs)
    q_idx = min(n - 1, math.ceil((n + 1) * (1.0 - alpha)) - 1)

    # Gate-only conformal threshold
    s_gate = np.sort(cal_probs)
    tau_gate_only = float(s_gate[q_idx]) + 1e-6

    # End-to-end conformal threshold (paired with frozen Track B edit indicator)
    if track_b_edited is not None:
        base_b_fpr = float(track_b_edited.mean())
        scores_e2e = np.where(track_b_edited > 0, cal_probs, -1.0)
        s_e2e = np.sort(scores_e2e)
        raw_tau_e2e = float(s_e2e[q_idx])
        # If Track B already has FPR <= alpha on cal set, tau_e2e <= 0; use a small sensible threshold floor
        # or report both exact conformal tau_e2e and balanced high-precision tau (e.g., max(tau_e2e, 0.50))
        tau_e2e = max(0.0, raw_tau_e2e + 1e-6)
        e2e_fpr_at_tau_e2e = float(((cal_probs >= tau_e2e) & (track_b_edited > 0)).mean())
        e2e_fpr_at_05 = float(((cal_probs >= 0.50) & (track_b_edited > 0)).mean())
        e2e_fpr_at_gate_tau = float(((cal_probs >= tau_gate_only) & (track_b_edited > 0)).mean())
        gate_pass_rate_at_05 = float((cal_probs >= 0.50).mean())
        gate_pass_rate_at_e2e = float((cal_probs >= tau_e2e).mean())
        return {
            "n_cal": n,
            "alpha": alpha,
            "track_b_raw_cal_fpr": round(base_b_fpr, 4),
            "tau_conformal_e2e": round(tau_e2e, 6),
            "tau_conformal_gate_only": round(tau_gate_only, 6),
            "e2e_cal_fpr_at_tau_e2e": round(e2e_fpr_at_tau_e2e, 4),
            "e2e_cal_fpr_at_0.50": round(e2e_fpr_at_05, 4),
            "e2e_cal_fpr_at_tau_gate_only": round(e2e_fpr_at_gate_tau, 4),
            "cal_routed_to_slm_at_tau_e2e": round(gate_pass_rate_at_e2e, 4),
            "cal_routed_to_slm_at_0.50": round(gate_pass_rate_at_05, 4),
            "cal_routed_to_slm_at_tau_gate_only": round(float((cal_probs >= tau_gate_only).mean()), 4),
        }

    return {
        "n_cal": n,
        "alpha": alpha,
        "tau_conformal_gate_only": round(tau_gate_only, 6),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="answerdotai/ModernBERT-base")
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--val_jsonl", required=True)
    ap.add_argument("--cal_jsonl", required=True)
    ap.add_argument("--track_b_cal_preds_jsonl", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(pathlib.Path(args.train_jsonl))
    val_rows = load_jsonl(pathlib.Path(args.val_jsonl))
    cal_rows = load_jsonl(pathlib.Path(args.cal_jsonl))

    print(
        f"[Track C Gate] Model={args.model} | train={len(train_rows):,} "
        f"(clean={sum(r['label']==0 for r in train_rows):,}) | val={len(val_rows):,} | cal={len(cal_rows):,}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def tok_fn(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    train_ds = Dataset.from_list([{"text": r["text"], "label": int(r["label"])} for r in train_rows]).map(tok_fn, batched=True)
    val_ds = Dataset.from_list([{"text": r["text"], "label": int(r["label"])} for r in val_rows]).map(tok_fn, batched=True)

    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(
        args.model,
        num_labels=2,
        id2label={0: "CLEAN", 1: "NEEDS_EDIT"},
        label2id={"CLEAN": 0, "NEEDS_EDIT": 1},
    )
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    model = AutoModelForSequenceClassification.from_pretrained(args.model, config=cfg)

    targs = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=128,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(20, int(0.05 * len(train_rows) / args.batch_size * args.epochs)),
        weight_decay=0.01,
        bf16=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f05",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=2,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    eval_res = trainer.evaluate()

    best_dir = out_dir / "model"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))

    # Conformal calibration on clean_ame_cal.jsonl (bf16 inference matching production)
    model = trainer.model.to(device="cuda", dtype=torch.bfloat16).eval()
    cal_texts = [r["x"] for r in cal_rows]
    cal_probs = predict_probs(model, tokenizer, cal_texts)

    track_b_edited = None
    if args.track_b_cal_preds_jsonl and pathlib.Path(args.track_b_cal_preds_jsonl).exists():
        b_preds = load_jsonl(pathlib.Path(args.track_b_cal_preds_jsonl))
        assert len(b_preds) == len(cal_rows), f"Cal len mismatch: {len(b_preds)} vs {len(cal_rows)}"
        track_b_edited = np.array([1 if norm_strict(r["pred"]) != norm_strict(r["x"]) else 0 for r in b_preds], dtype=np.int32)

    cal_info = calibrate_conformal_threshold(cal_probs, track_b_edited, alpha=args.alpha)
    lat_info = benchmark_gate_latency_ms(model, tokenizer, cal_texts[:500])

    # Also evaluate threshold sweep on val_rows to pick optimal operating point subject to conformal constraint
    val_probs = predict_probs(model, tokenizer, [r["text"] for r in val_rows])
    val_labels = np.array([int(r["label"]) for r in val_rows])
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
        cal_route = float((cal_probs >= tau).mean())
        cal_e2e_fpr = float(((cal_probs >= tau) & (track_b_edited > 0)).mean()) if track_b_edited is not None else None
        sweep.append(
            {
                "tau": tau,
                "val_precision": round(p, 4),
                "val_recall": round(r, 4),
                "val_f05": round(f05, 4),
                "val_clean_fpr": round(fp / max(fp + tn, 1), 4),
                "cal_clean_routed_rate": round(cal_route, 4),
                "cal_e2e_fpr": round(cal_e2e_fpr, 4) if cal_e2e_fpr is not None else None,
            }
        )

    summary = {
        "track": "track_c_gate",
        "model": args.model,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "val_metrics_at_0.5": {k: round(float(v), 4) for k, v in eval_res.items() if isinstance(v, (int, float))},
        "conformal_calibration": cal_info,
        "threshold_sweep": sweep,
        "gpu_latency_batch1_ms": lat_info,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Track C Gate] DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
