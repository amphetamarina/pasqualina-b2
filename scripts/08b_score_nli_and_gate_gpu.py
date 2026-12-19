#!/usr/bin/env python3
"""Colab GPU script: Score bidirectional DeBERTa-v3 NLI Semantic Preservation for all
evaluated models AND apply Track C ModernBERT gate across all eval suites.
"""

import argparse
import inspect
import json
import pathlib
import time
import unicodedata

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(p: pathlib.Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def norm_strict(s: str) -> str:
    return unicodedata.normalize("NFC", s).strip()


def _dtype_kwarg(dtype: torch.dtype) -> dict:
    """Use `dtype` on transformers>=5 and `torch_dtype` on transformers 4.x."""
    params = inspect.signature(AutoModelForSequenceClassification.from_pretrained).parameters
    if "dtype" in params:
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


@torch.inference_mode()
def score_gate_probs(gate_dir: pathlib.Path, texts: list[str], batch_size: int = 256) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(str(gate_dir))
    mod = AutoModelForSequenceClassification.from_pretrained(str(gate_dir), **_dtype_kwarg(torch.bfloat16)).cuda().eval()
    probs = []
    for i in range(0, len(texts), batch_size):
        inp = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        p1 = torch.softmax(mod(**inp).logits.float(), dim=-1)[:, 1].cpu().numpy()
        probs.append(p1)
    del mod
    torch.cuda.empty_cache()
    return np.concatenate(probs) if probs else np.zeros(0, dtype=np.float32)


@torch.inference_mode()
def run_track_c_gating(
    preds_root: pathlib.Path,
    track_b_tag: str,
    gate_model_dir: pathlib.Path,
    gate_summary_json: pathlib.Path,
    out_tag: str,
    tau_override: float | None = None,
) -> dict:
    gate_sum = json.loads(gate_summary_json.read_text(encoding="utf-8"))
    cal = gate_sum["conformal_calibration"]
    if tau_override is not None:
        tau = tau_override
    else:
        # Use conformal e2e threshold if > 0.05; if Track B already achieved < alpha raw FPR,
        # choose the threshold on val that maximizes gate F0.5 while keeping cal_e2e_fpr <= alpha and cal_clean_routed <= 0.15
        tau_e2e = float(cal.get("tau_conformal_e2e", 0.50))
        tau_gate = float(cal.get("tau_conformal_gate_only", 0.50))
        alpha = float(cal.get("alpha", 0.04))
        sweep = gate_sum.get("threshold_sweep", [])
        feasible = [s for s in sweep if (s.get("cal_e2e_fpr") is None or s["cal_e2e_fpr"] <= alpha)]
        if tau_e2e > 0.05:
            tau = tau_e2e
        elif feasible:
            # Pick highest val_f05 among thresholds that route <= 25% of clean cal to SLM (real latency win!)
            efficient = [s for s in feasible if s["cal_clean_routed_rate"] <= 0.25]
            pool = efficient if efficient else feasible
            tau = float(max(pool, key=lambda s: s["val_f05"])["tau"])
        else:
            tau = min(0.50, tau_gate)

    print(f"[Track C Apply] Using threshold tau={tau:.4f} on {track_b_tag} -> {out_tag}", flush=True)
    suites = ["conll2014_test", "wi_dev", "fce_pt_test", "pt_en_calque_test", "clean_ame_fpr_test"]
    out_dir = preds_root / out_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load gate once
    tok = AutoTokenizer.from_pretrained(str(gate_model_dir))
    mod = AutoModelForSequenceClassification.from_pretrained(str(gate_model_dir), **_dtype_kwarg(torch.bfloat16)).cuda().eval()

    routing_stats = {}
    for suite in suites:
        rows = load_jsonl(preds_root / track_b_tag / f"{suite}.preds.jsonl")
        texts = [r["x"] for r in rows]
        probs = []
        for i in range(0, len(texts), 256):
            inp = tok(texts[i : i + 256], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
            p1 = torch.softmax(mod(**inp).logits.float(), dim=-1)[:, 1].cpu().numpy()
            probs.append(p1)
        probs = np.concatenate(probs)

        gated_rows = []
        routed = 0
        for r, p1 in zip(rows, probs):
            send_to_slm = bool(p1 >= tau)
            if send_to_slm:
                routed += 1
                pred = r["pred"]
            else:
                pred = r["x"]
            gated_rows.append({**r, "pred": pred, "gate_prob": round(float(p1), 5), "routed_to_slm": send_to_slm})
        write_jsonl(out_dir / f"{suite}.preds.jsonl", gated_rows)
        routing_stats[suite] = {
            "n": len(rows),
            "routed_to_slm": routed,
            "routed_rate": round(routed / max(len(rows), 1), 4),
        }
        print(f"  [Track C {suite:20s}] routed={routed}/{len(rows)} ({routing_stats[suite]['routed_rate']*100:.1f}%)", flush=True)

    del mod
    torch.cuda.empty_cache()

    info = {
        "tag": out_tag,
        "base_track_b": track_b_tag,
        "tau": tau,
        "gate_latency_ms": gate_sum["gpu_latency_batch1_ms"],
        "routing_stats": routing_stats,
    }
    (out_dir / "track_c_routing.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


@torch.inference_mode()
def score_nli_all(preds_root: pathlib.Path, tags: list[str], nli_model_name: str, batch_size: int = 256) -> dict:
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(nli_model_name)
    mod = AutoModelForSequenceClassification.from_pretrained(nli_model_name, **_dtype_kwarg(torch.bfloat16)).cuda().eval()
    id2label = {int(k): v.lower() for k, v in mod.config.id2label.items()}
    ent_idx = [k for k, v in id2label.items() if "entail" in v][0]
    con_idx = [k for k, v in id2label.items() if "contra" in v][0]

    def bidir_scores(pairs: list[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not pairs:
            z = np.zeros(0, dtype=np.float32)
            return z, z, z
        xs = [a for a, _ in pairs]
        ys = [b for _, b in pairs]
        ef, cf, eb, cb = [], [], [], []
        for i in range(0, len(xs), batch_size):
            inp = tok(xs[i : i + batch_size], ys[i : i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
            pf = torch.softmax(mod(**inp).logits.float(), dim=-1).cpu().numpy()
            ef.append(pf[:, ent_idx])
            cf.append(pf[:, con_idx])

            inp2 = tok(ys[i : i + batch_size], xs[i : i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
            pb = torch.softmax(mod(**inp2).logits.float(), dim=-1).cpu().numpy()
            eb.append(pb[:, ent_idx])
            cb.append(pb[:, con_idx])

        ef_a, cf_a = np.concatenate(ef), np.concatenate(cf)
        eb_a, cb_a = np.concatenate(eb), np.concatenate(cb)
        return np.minimum(ef_a, eb_a), 0.5 * (ef_a + eb_a), np.maximum(cf_a, cb_a)

    suites = ["conll2014_test", "wi_dev", "fce_pt_test", "pt_en_calque_test", "clean_ame_fpr_test"]
    results = {}
    for tag in tags:
        results[tag] = {}
        for suite in suites:
            p = preds_root / tag / f"{suite}.preds.jsonl"
            if not p.exists():
                continue
            rows = load_jsonl(p)
            edited_idx = [i for i, r in enumerate(rows) if norm_strict(r["x"]) != norm_strict(r["pred"])]
            pairs = [(rows[i]["x"], rows[i]["pred"]) for i in edited_idx]
            min_ent, mean_ent, max_con = bidir_scores(pairs)

            # Full-suite arrays (identical sentences have entail=1.0, contra=0.0)
            all_min_ent = np.ones(len(rows), dtype=np.float32)
            all_mean_ent = np.ones(len(rows), dtype=np.float32)
            all_max_con = np.zeros(len(rows), dtype=np.float32)
            for idx, me, avge, mc in zip(edited_idx, min_ent, mean_ent, max_con):
                all_min_ent[idx] = me
                all_mean_ent[idx] = avge
                all_max_con[idx] = mc

            results[tag][suite] = {
                "n_total": len(rows),
                "n_edited": len(edited_idx),
                "all_mean_min_entail": round(float(all_min_ent.mean()), 4),
                "all_mean_avg_entail": round(float(all_mean_ent.mean()), 4),
                "all_contra_gt_0.1_rate": round(float((all_max_con > 0.10).mean()), 4),
                "all_contra_gt_0.5_rate": round(float((all_max_con > 0.50).mean()), 4),
                "edited_mean_min_entail": round(float(min_ent.mean()), 4) if len(min_ent) else 1.0,
                "edited_mean_avg_entail": round(float(mean_ent.mean()), 4) if len(mean_ent) else 1.0,
                "edited_contra_gt_0.1_rate": round(float((max_con > 0.10).mean()), 4) if len(max_con) else 0.0,
                "edited_contra_gt_0.5_rate": round(float((max_con > 0.50).mean()), 4) if len(max_con) else 0.0,
            }
            print(
                f"  [NLI {tag:22s} | {suite:18s}] edited={len(edited_idx):4d} | "
                f"all_min_ent={results[tag][suite]['all_mean_min_entail']:.4f} | "
                f"ed_min_ent={results[tag][suite]['edited_mean_min_entail']:.4f} | "
                f"ed_con>0.5={results[tag][suite]['edited_contra_gt_0.5_rate']*100:.2f}%",
                flush=True,
            )

    del mod
    torch.cuda.empty_cache()
    print(f"[NLI] Scored all suites in {time.perf_counter()-t0:.1f}s", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds_root", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--track_b_tag", default=None)
    ap.add_argument("--gate_model_dir", default=None)
    ap.add_argument("--gate_summary_json", default=None)
    ap.add_argument("--track_c_tag", default="track_c_gated_4b")
    ap.add_argument("--nli_model", default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    ap.add_argument("--out_json", default="nli_semantic_scores.json", help="Output filename under --preds_root (or absolute path)")
    args = ap.parse_args()

    preds_root = pathlib.Path(args.preds_root)
    all_tags = list(args.tags)

    if args.track_b_tag and args.gate_model_dir and args.gate_summary_json:
        run_track_c_gating(
            preds_root=preds_root,
            track_b_tag=args.track_b_tag,
            gate_model_dir=pathlib.Path(args.gate_model_dir),
            gate_summary_json=pathlib.Path(args.gate_summary_json),
            out_tag=args.track_c_tag,
        )
        if args.track_c_tag not in all_tags:
            all_tags.append(args.track_c_tag)

    nli_res = score_nli_all(preds_root, all_tags, args.nli_model)
    out_path = pathlib.Path(args.out_json)
    if not out_path.is_absolute():
        out_path = preds_root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nli_res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
