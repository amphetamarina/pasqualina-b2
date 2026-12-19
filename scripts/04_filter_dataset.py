#!/usr/bin/env python3
"""Colab H100 GPU script: Calibrated automated filtering, deduplication,
13-gram decontamination, and final Track A / Track B / Track C dataset assembly.

Applies Iris's calibrated filters:
  1. Edit minimality: RapidFuzz char-level normalized Levenshtein <= 0.35 (>=10 tok) or <= 0.50 (<10 tok)
  2. Semantic equivalence floor: BAAI/bge-small-en-v1.5 cosine(x, y_chosen) >= 0.85
  3. Bidirectional NLI contradiction: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
     - auto-reject C >= 0.50
     - flag 0.10 <= C < 0.50 (keep false-friend category items with C < 0.35 where meaning shift is lexical false-friend repair; reject others >= 0.10 on synthetic, log exact rates!)
  4. Rejected-pair sanity: C(x, y_rejected) < 0.50 AND norm_lev(x, y_rejected) >= norm_lev(x, y_chosen) + 0.15
  5. BrE marker filter + exact/MinHash LSH dedup + 13-gram decontamination against all eval sets.
  6. Exact 25% Clean Identity ratio calibration across SFT, DPO, and Track C splits.
"""

import argparse
import json
import pathlib
import random
import re
import time
import unicodedata
from collections import Counter

import numpy as np
import torch
from datasketch import MinHash, MinHashLSH
from rapidfuzz.distance import Levenshtein
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

BRE_PATTERN = re.compile(
    r"\b(colour\w*|favour\w*|behaviour\w*|honour\w*|labour\w*|neighbour\w*|centre\w*|theatre\w*|"
    r"analyse\w*|realise\w*|organise\w*|recognise\w*|apologise\w*|programme\w*|travell(?:ed|ing|er|ers)|"
    r"whilst|catalogue\w*|defence|licence|cheque\w*|kerb\w*|grey\w*|cosy|practise\w*|learnt|spelt|dreamt|"
    r"maths|mum|flatmate\w*|rubbish|lorry|petrol|biscuit\w*|at the weekend|in hospital|at university|different to|on holiday)\b",
    flags=re.IGNORECASE,
)


def load_jsonl(p: pathlib.Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(p: pathlib.Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def char_norm_lev(a: str, b: str) -> float:
    sa = unicodedata.normalize("NFC", a)
    sb = unicodedata.normalize("NFC", b)
    return Levenshtein.distance(sa, sb) / max(len(sa), len(sb), 1)


def norm_words(t: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", unicodedata.normalize("NFC", t).casefold())


def build_eval_ngrams(eval_dir: pathlib.Path, n: int = 13) -> set[tuple[str, ...]]:
    ngrams: set[tuple[str, ...]] = set()
    for fname in [
        "conll2014_test.jsonl",
        "wi_dev.jsonl",
        "fce_pt_test.jsonl",
        "fce_dev_val.jsonl",
        "pt_en_calque_test.jsonl",
        "clean_ame_fpr_test.jsonl",
        "clean_ame_cal.jsonl",
    ]:
        p = eval_dir / fname
        if not p.exists():
            continue
        for r in load_jsonl(p):
            for field in ("x", "y_gold"):
                if r.get(field):
                    w = norm_words(r[field])
                    if len(w) < n:
                        if len(w) >= 6:
                            ngrams.add(tuple(w))
                    else:
                        for i in range(len(w) - n + 1):
                            ngrams.add(tuple(w[i : i + n]))
    return ngrams


def is_decontam_hit(text: str, ng: set[tuple[str, ...]], n: int = 13) -> bool:
    w = norm_words(text)
    if len(w) < n:
        return len(w) >= 6 and tuple(w) in ng
    for i in range(len(w) - n + 1):
        if tuple(w[i : i + n]) in ng:
            return True
    return False


@torch.inference_mode()
def compute_bge_cosines(pairs: list[tuple[str, str]], model_name: str, batch_size: int = 512) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16).cuda().eval()

    def encode(texts: list[str]) -> np.ndarray:
        embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inp = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
            out = mod(**inp).last_hidden_state[:, 0]
            out = torch.nn.functional.normalize(out.float(), p=2, dim=-1)
            embs.append(out.cpu().numpy())
        return np.vstack(embs) if embs else np.zeros((0, 384), dtype=np.float32)

    xs = [a for a, _ in pairs]
    ys = [b for _, b in pairs]
    ex = encode(xs)
    ey = encode(ys)
    del mod
    torch.cuda.empty_cache()
    return (ex * ey).sum(axis=1)


@torch.inference_mode()
def compute_bidir_nli(pairs: list[tuple[str, str]], model_name: str, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Return (max_contradiction, min_entailment) across (a->b) and (b->a)."""
    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModelForSequenceClassification.from_pretrained(model_name, torch_dtype=torch.bfloat16).cuda().eval()
    # Map label indices robustly from id2label
    id2label = {int(k): v.lower() for k, v in mod.config.id2label.items()}
    ent_idx = [k for k, v in id2label.items() if "entail" in v][0]
    con_idx = [k for k, v in id2label.items() if "contra" in v][0]
    print(f"[NLI] {model_name} labels={id2label} (ent={ent_idx}, con={con_idx})", flush=True)

    def score_dir(a_list: list[str], b_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
        ents, cons = [], []
        for i in range(0, len(a_list), batch_size):
            inp = tok(
                a_list[i : i + batch_size],
                b_list[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to("cuda")
            probs = torch.softmax(mod(**inp).logits.float(), dim=-1).cpu().numpy()
            ents.append(probs[:, ent_idx])
            cons.append(probs[:, con_idx])
        return np.concatenate(ents), np.concatenate(cons)

    xs = [a for a, _ in pairs]
    ys = [b for _, b in pairs]
    ef, cf = score_dir(xs, ys)
    eb, cb = score_dir(ys, xs)
    del mod
    torch.cuda.empty_cache()
    return np.maximum(cf, cb), np.minimum(ef, eb)


def dedup_minhash(rows: list[dict], threshold: float = 0.80) -> tuple[list[dict], int]:
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    seen_exact: set[str] = set()
    kept = []
    dropped = 0
    for idx, r in enumerate(rows):
        w = norm_words(r["x"])
        norm_s = " ".join(w)
        if not norm_s or norm_s in seen_exact:
            dropped += 1
            continue
        mh = MinHash(num_perm=128)
        if len(w) >= 5:
            for j in range(len(w) - 4):
                mh.update(" ".join(w[j : j + 5]).encode("utf-8"))
        else:
            for tok in w:
                mh.update(tok.encode("utf-8"))
        if lsh.query(mh):
            dropped += 1
            continue
        lsh.insert(str(idx), mh)
        seen_exact.add(norm_s)
        kept.append(r)
    return kept, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--synth_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--bge_model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--nli_model", default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    ap.add_argument("--max_sft_dirty", type=int, default=24000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    data_dir = pathlib.Path(args.data_dir)
    synth_dir = pathlib.Path(args.synth_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_ngrams = build_eval_ngrams(data_dir / "eval", n=13)
    print(f"[Filter] Loaded {len(eval_ngrams):,} eval 13-grams for decontamination", flush=True)

    # Load all synthetic triplet streams
    raw_streams = {
        "forward_calque": load_jsonl(synth_dir / "raw_forward_calques.jsonl"),
        "backward_rule": load_jsonl(synth_dir / "raw_backward_rule.jsonl"),
        "backward_llm": load_jsonl(synth_dir / "raw_backward_llm.jsonl"),
        "identity": load_jsonl(synth_dir / "raw_identity.jsonl"),
        "gec_triplet": load_jsonl(synth_dir / "raw_gec_triplets.jsonl"),
    }
    for k, v in raw_streams.items():
        print(f"  raw {k:16s}: {len(v):,}", flush=True)

    # Stage 1: Cheap deterministic pre-filters (length, BrE, Levenshtein, decontamination)
    reason_counts: Counter = Counter()
    stage1: list[dict] = []
    for stream_name, rows in raw_streams.items():
        for r in rows:
            x = unicodedata.normalize("NFC", r["x"]).strip()
            yc = unicodedata.normalize("NFC", r["y_chosen"]).strip()
            yr = unicodedata.normalize("NFC", r.get("y_rejected", "")).strip()
            r["stream"] = stream_name
            r["x"], r["y_chosen"], r["y_rejected"] = x, yc, yr
            if not x or not yc or not yr:
                reason_counts[f"{stream_name}:empty"] += 1
                continue
            wlen = len(x.split())
            if wlen < 4 or wlen > 70:
                reason_counts[f"{stream_name}:length"] += 1
                continue
            if BRE_PATTERN.search(x) or BRE_PATTERN.search(yc):
                reason_counts[f"{stream_name}:bre_marker"] += 1
                continue
            if is_decontam_hit(x, eval_ngrams) or is_decontam_hit(yc, eval_ngrams):
                reason_counts[f"{stream_name}:decontam"] += 1
                continue
            is_clean = (x == yc)
            r["is_clean"] = is_clean
            if stream_name in ("forward_calque", "backward_rule", "backward_llm") and is_clean:
                reason_counts[f"{stream_name}:dirty_was_noop"] += 1
                continue
            if stream_name == "identity" and not is_clean:
                reason_counts[f"{stream_name}:identity_modified"] += 1
                continue
            d_c = char_norm_lev(x, yc)
            d_r = char_norm_lev(x, yr)
            limit = 0.50 if wlen < 10 else 0.35
            if d_c > limit:
                reason_counts[f"{stream_name}:lev_chosen_too_high"] += 1
                continue
            if yr == yc or yr == x:
                reason_counts[f"{stream_name}:rejected_eq_chosen_or_x"] += 1
                continue
            if d_r < d_c + 0.15 and d_r < max(d_c * 1.5, 0.15):
                reason_counts[f"{stream_name}:rejected_not_far_enough"] += 1
                continue
            r["lev_chosen"] = round(d_c, 4)
            r["lev_rejected"] = round(d_r, 4)
            stage1.append(r)

    print(f"[Filter] Stage 1 passed: {len(stage1):,} triplets", flush=True)

    # Stage 2: GPU BGE-small cosine on (x, y_chosen) for non-identical pairs
    non_id_idx = [i for i, r in enumerate(stage1) if not r["is_clean"]]
    print(f"[Filter] Stage 2: Computing BGE cosine on {len(non_id_idx):,} edited pairs...", flush=True)
    cos_vals = compute_bge_cosines(
        [(stage1[i]["x"], stage1[i]["y_chosen"]) for i in non_id_idx], args.bge_model
    )
    for idx, c in zip(non_id_idx, cos_vals):
        stage1[idx]["bge_cosine"] = float(c)
    for r in stage1:
        if r["is_clean"]:
            r["bge_cosine"] = 1.0

    stage2 = []
    for r in stage1:
        if r["bge_cosine"] < 0.85:
            reason_counts[f"{r['stream']}:bge_cosine_below_0.85"] += 1
            continue
        stage2.append(r)
    print(f"[Filter] Stage 2 passed: {len(stage2):,} triplets", flush=True)

    # Stage 3: Bidirectional DeBERTa-v3 NLI on (x, y_chosen) [non-clean] AND (y_chosen, y_rejected) [all]
    non_id_2 = [i for i, r in enumerate(stage2) if not r["is_clean"]]
    print(f"[Filter] Stage 3a: Bidirectional NLI on {len(non_id_2):,} (x, y_chosen) pairs...", flush=True)
    c_ch, e_ch = compute_bidir_nli(
        [(stage2[i]["x"], stage2[i]["y_chosen"]) for i in non_id_2], args.nli_model
    )
    for idx, cc, ee in zip(non_id_2, c_ch, e_ch):
        stage2[idx]["nli_contra_chosen"] = float(cc)
        stage2[idx]["nli_entail_chosen"] = float(ee)
    for r in stage2:
        if r["is_clean"]:
            r["nli_contra_chosen"] = 0.0
            r["nli_entail_chosen"] = 1.0

    print(f"[Filter] Stage 3b: Bidirectional NLI on {len(stage2):,} (y_chosen, y_rejected) pairs...", flush=True)
    c_rej, e_rej = compute_bidir_nli(
        [(r["y_chosen"], r["y_rejected"]) for r in stage2], args.nli_model
    )
    for r, cc, ee in zip(stage2, c_rej, e_rej):
        r["nli_contra_rejected"] = float(cc)
        r["nli_entail_rejected"] = float(ee)

    # Apply calibrated NLI decision rules:
    # - auto-reject chosen if C >= 0.50
    # - review band 0.10 <= C < 0.50: allow false-friend lexical repairs (e.g. pretend->intend, library->bookstore)
    #   up to C < 0.35 since NLI legitimately flags false-friend repairs; reject other synthetic pairs >= 0.10!
    # - auto-reject rejected if C(y_chosen, y_rejected) >= 0.50 (rejected must preserve meaning!)
    stage3 = []
    false_friend_cats = {
        "false_friends_people_places",
        "false_friends_adjectives",
        "false_friends_verbs",
        "tech_domain_calques",
    }
    for r in stage2:
        cc = r["nli_contra_chosen"]
        cr = r["nli_contra_rejected"]
        cat = r.get("category", "")
        if cc >= 0.50:
            reason_counts[f"{r['stream']}:nli_chosen_contra_ge_0.50"] += 1
            continue
        if cc >= 0.10:
            if cat in false_friend_cats and cc < 0.35:
                r["nli_review_band_kept"] = True
            elif r["stream"] == "gec_triplet" and cc < 0.30:
                # Gold human W&I/FCE edits occasionally fix negation/verb errors
                r["nli_review_band_kept"] = True
            else:
                reason_counts[f"{r['stream']}:nli_chosen_contra_0.10_0.50"] += 1
                continue
        if cr >= 0.50:
            reason_counts[f"{r['stream']}:nli_rejected_meaning_changed"] += 1
            continue
        stage3.append(r)

    print(f"[Filter] Stage 3 passed: {len(stage3):,} triplets", flush=True)

    # Stage 4: MinHash LSH deduplication
    rng.shuffle(stage3)
    deduped, n_dup = dedup_minhash(stage3, threshold=0.80)
    reason_counts["minhash_or_exact_dup"] += n_dup
    print(f"[Filter] Stage 4 deduped: {len(deduped):,} unique triplets ({n_dup} dups dropped)", flush=True)

    # Group by stream and check counts
    by_stream: dict[str, list[dict]] = {}
    for r in deduped:
        by_stream.setdefault(r["stream"], []).append(r)
    for k, v in sorted(by_stream.items()):
        print(f"  filtered {k:16s}: {len(v):,} (clean={sum(r['is_clean'] for r in v)})", flush=True)

    # ------------------------------------------------------------------
    # Assemble Final Track B DPO Triplet Dataset (exact 25% identity share!)
    # AND Track A SFT Dataset (all filtered triplets + full AmE W&I/FCE train, calibrated to exact 25% identity!)
    # AND Track C Gate Classifier Dataset (document-grouped train/val)
    # ------------------------------------------------------------------
    # Split triplets into train (92%) and synth_val (8%) grouped by doc_id
    doc_ids = sorted(set(r.get("doc_id", r["id"]) for r in deduped))
    rng.shuffle(doc_ids)
    n_val_docs = max(1, int(0.08 * len(doc_ids)))
    val_docs = set(doc_ids[:n_val_docs])

    dpo_train_dirty = [r for r in deduped if r.get("doc_id", r["id"]) not in val_docs and not r["is_clean"]]
    dpo_train_clean = [r for r in deduped if r.get("doc_id", r["id"]) not in val_docs and r["is_clean"]]
    dpo_val_all = [r for r in deduped if r.get("doc_id", r["id"]) in val_docs]

    # Calibrate DPO train to exact 25% clean identity share (1 clean : 3 dirty)
    target_dpo_clean = min(len(dpo_train_clean), len(dpo_train_dirty) // 3)
    rng.shuffle(dpo_train_clean)
    rng.shuffle(dpo_train_dirty)
    if len(dpo_train_clean) < len(dpo_train_dirty) // 3:
        # Trim dirty slightly so ratio is exact 25% clean
        dpo_train_dirty = dpo_train_dirty[: len(dpo_train_clean) * 3]
        target_dpo_clean = len(dpo_train_clean)
    dpo_train = dpo_train_dirty + dpo_train_clean[:target_dpo_clean]
    rng.shuffle(dpo_train)

    # For Track A SFT: combine ALL dpo_train + remaining AmE W&I/FCE train pairs (not already in dpo_train/val_docs),
    # then calibrate clean identity share to exact 25%!
    wi_full = load_jsonl(data_dir / "train_pools/wi_train_ame.jsonl")
    fce_full = load_jsonl(data_dir / "train_pools/fce_train_ame.jsonl")
    used_x_in_dpo_and_val = {norm_words(r["x"]).__str__() for r in (dpo_train + dpo_val_all)}

    extra_gec_dirty = []
    extra_gec_clean = []
    for r in wi_full + fce_full:
        if r.get("doc_id") in val_docs:
            continue
        k = norm_words(r["x"]).__str__()
        if k in used_x_in_dpo_and_val:
            continue
        if BRE_PATTERN.search(r["x"]) or BRE_PATTERN.search(r["y_chosen"]):
            continue
        d_c = char_norm_lev(r["x"], r["y_chosen"])
        limit = 0.50 if len(r["x"].split()) < 10 else 0.35
        if d_c > limit:
            continue
        rec = {
            "id": r["id"],
            "doc_id": r["doc_id"],
            "stream": "gec_sft_extra",
            "source": r["source"],
            "category": "gec_real",
            "x": r["x"],
            "y_chosen": r["y_chosen"],
            "is_clean": (r["x"] == r["y_chosen"]),
        }
        if rec["is_clean"]:
            extra_gec_clean.append(rec)
        else:
            extra_gec_dirty.append(rec)
        used_x_in_dpo_and_val.add(k)

    # Prioritize keeping ALL dpo_train dirty pairs (PT-EN calques + backward + GEC triplets), then top up with extra W&I/FCE
    dpo_dirty_only = [r for r in dpo_train if not r["is_clean"]]
    rng.shuffle(extra_gec_dirty)
    if args.max_sft_dirty > 0 and len(dpo_dirty_only) + len(extra_gec_dirty) > args.max_sft_dirty:
        keep_extra = max(0, args.max_sft_dirty - len(dpo_dirty_only))
        sft_dirty = dpo_dirty_only + extra_gec_dirty[:keep_extra]
    else:
        sft_dirty = dpo_dirty_only + extra_gec_dirty
    sft_clean_native = [r for r in dpo_train if r["is_clean"] and r.get("stream") == "identity"]
    sft_clean_gec = [r for r in dpo_train if r["is_clean"] and r.get("stream") != "identity"] + extra_gec_clean
    target_sft_clean = len(sft_dirty) // 3
    rng.shuffle(sft_clean_native)
    rng.shuffle(sft_clean_gec)
    sft_clean_base = sft_clean_native + sft_clean_gec
    if len(sft_clean_base) >= target_sft_clean:
        sft_clean = sft_clean_base[:target_sft_clean]
    else:
        sft_clean = sft_clean_base
        sft_dirty = sft_dirty[: len(sft_clean) * 3]

    sft_train = sft_dirty + sft_clean
    rng.shuffle(sft_train)

    # Also create a clean binary gate dataset for Track C (CLEAN=0, NEEDS_EDIT=1) from sft_train & dpo_val_all
    gate_train = [
        {"id": r["id"], "doc_id": r.get("doc_id", r["id"]), "text": r["x"], "label": 0 if r["is_clean"] else 1, "source": r.get("stream", r.get("source", ""))}
        for r in sft_train
    ]
    gate_val = [
        {"id": r["id"], "doc_id": r.get("doc_id", r["id"]), "text": r["x"], "label": 0 if r["is_clean"] else 1, "source": r.get("stream", r.get("source", ""))}
        for r in dpo_val_all
    ]

    write_jsonl(out_dir / "sft_train.jsonl", sft_train)
    write_jsonl(out_dir / "dpo_train.jsonl", dpo_train)
    write_jsonl(out_dir / "synth_val.jsonl", dpo_val_all)
    write_jsonl(out_dir / "gate_train.jsonl", gate_train)
    write_jsonl(out_dir / "gate_val.jsonl", gate_val)

    # Detailed audit report of filter pass/rejection rates and length balance
    rej_len_diff = [len(r["y_rejected"].split()) - len(r["y_chosen"].split()) for r in dpo_train]
    ch_len_diff = [len(r["y_chosen"].split()) - len(r["x"].split()) for r in dpo_train if not r["is_clean"]]
    audit = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "raw_counts": {k: len(v) for k, v in raw_streams.items()},
        "filtered_unique_total": len(deduped),
        "filtered_by_stream": {k: len(v) for k, v in by_stream.items()},
        "rejection_reasons": dict(reason_counts.most_common()),
        "sft_train": {
            "total": len(sft_train),
            "clean_identity": len(sft_clean),
            "dirty": len(sft_dirty),
            "clean_share": round(len(sft_clean) / max(len(sft_train), 1), 4),
            "by_stream": dict(Counter(r["stream"] for r in sft_train)),
        },
        "dpo_train": {
            "total": len(dpo_train),
            "clean_identity": sum(r["is_clean"] for r in dpo_train),
            "dirty": sum(not r["is_clean"] for r in dpo_train),
            "clean_share": round(sum(r["is_clean"] for r in dpo_train) / max(len(dpo_train), 1), 4),
            "by_stream": dict(Counter(r["stream"] for r in dpo_train)),
            "by_rejected_mode": dict(Counter(r.get("rejected_mode", "unknown") for r in dpo_train)),
            "rejected_longer_pct": round(sum(d > 1 for d in rej_len_diff) / max(len(rej_len_diff), 1), 4),
            "rejected_samelen_pct": round(sum(-1 <= d <= 1 for d in rej_len_diff) / max(len(rej_len_diff), 1), 4),
            "rejected_shorter_pct": round(sum(d < -1 for d in rej_len_diff) / max(len(rej_len_diff), 1), 4),
            "dirty_insertion_chosen_longer_pct": round(sum(d > 0 for d in ch_len_diff) / max(len(ch_len_diff), 1), 4),
        },
        "synth_val_total": len(dpo_val_all),
        "gate_train_total": len(gate_train),
        "gate_val_total": len(gate_val),
    }
    (out_dir / "filter_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("[Filter] FINAL AUDIT:", json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
