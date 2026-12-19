#!/usr/bin/env python3
"""Phase 0/1: Prepare frozen held-out eval benchmarks, base GEC train pools,
clean native AmE pools, and deterministic backward-corrupted PT-EN calques.

Outputs under data/processed/:
  eval/
    conll2014_test.jsonl             (1,312 sents, 50 essay IDs, BrE flags)
    wi_dev.jsonl                     (4,384 sents, doc clusters, BrE flags)
    fce_dev_val.jsonl                (checkpoint selection val, excluding held-out pt docs)
    fce_pt_test.jsonl + .m2          (20 authentic human PT-L1 FCE docs, held out!)
    pt_en_calque_test.jsonl + .m2    (held-out 18 seed + 250 backward real-AmE calques; zero teacher bias)
    pilot_200.jsonl                  (200-item teacher pilot: 100 W&I dev sample + 36 seed calques + 64 clean AmE)
    clean_ame_cal.jsonl              (2,000 clean native AmE sents for Track C conformal risk calibration)
    clean_ame_fpr_test.jsonl         (1,200 clean native AmE sents across tech/wiki/business for Clean FPR eval)
  train_pools/
    wi_train_ame.jsonl               (AmE-filtered W&I train from JSON, naturally detokenized)
    fce_train_ame.jsonl              (AmE-filtered FCE train from JSON, excluding held-out PT test docs)
    clean_ame_seeds_train.jsonl      (~30,000 clean native AmE sents, doc-disjoint from eval/cal)
    backward_calque_train.jsonl      (deterministic rule-corrupted PT-EN calques from train AmE seeds)
    fewshot_anchors_18.jsonl         (18 few-shot synthesis anchors, strictly disjoint from pt_en_calque_test)
"""

import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import unicodedata
from collections import Counter

import spacy
from datasets import load_dataset

from pasqualina.calque_taxonomy import (
    CATEGORIES,
    SEED_TRIPLETS,
    apply_backward_corruption,
)
from pasqualina.dialect import has_bre_marker
from pasqualina.filtering import build_ngram_index, is_contaminated
from pasqualina.m2_utils import extract_pairs_from_bea_json, parse_m2_file
from pasqualina.tokenization import normalize_lenient

_default_root = pathlib.Path("/work/pasquialina-new")
ROOT = pathlib.Path(os.environ.get("PASQ_ROOT", _default_root if _default_root.exists() else pathlib.Path(__file__).resolve().parents[1]))
RAW = ROOT / "data/raw"
OUT_EVAL = ROOT / "data/processed/eval"
OUT_TRAIN = ROOT / "data/processed/train_pools"
_errant_on_path = shutil.which("errant_parallel")
ERRANT_BIN = pathlib.Path(
    os.environ.get(
        "ERRANT_BIN",
        str(pathlib.Path(_errant_on_path).parent) if _errant_on_path else str(ROOT / ".venv/bin"),
    )
)

SEED = 42


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def clean_sentence_ok(text: str) -> bool:
    """Strict prose cleanliness filter for native American English sentences."""
    s = normalize_lenient(text)
    if not (45 <= len(s) <= 260):
        return False
    words = s.split()
    if not (8 <= len(words) <= 38):
        return False
    if not s[0].isupper() or not s[0].isalpha():
        return False
    if s[-1] not in ".?!":
        return False
    if has_bre_marker(s):
        return False
    # Reject markup, URLs, emails, citations, weird symbols
    if re.search(r"https?://|www\.|@|\[|\]|\{|\}|\\|\||<|>|=|\*|`|~|\^|_|;|@", s):
        return False
    # Reject unbalanced quotes or parentheses
    if s.count('"') % 2 != 0 or s.count("(") != s.count(")"):
        return False
    if s.startswith(('"', "'", "-", "•")):
        return False
    # Reject Wikipedia/article artifacts or excessive numbers/caps
    if " @-@ " in s or " @,@ " in s or " @.@ " in s:
        return False
    # Keep mostly ASCII printable
    if any(ord(ch) > 126 for ch in s):
        return False
    letters = [c for c in s if c.isalpha()]
    if len(letters) < 30:
        return False
    upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
    if upper_ratio > 0.22:
        return False
    digit_ratio = sum(1 for c in s if c.isdigit()) / len(s)
    if digit_ratio > 0.12:
        return False
    # Reject common broken sentence fragments, WikiText spacing artifacts, or informal typos
    if re.search(r"\b(idk|imo|tbh|lol|lmao|wtf|btw|gonna|wanna|gotta|ain't|u|ur)\b", s, re.I):
        return False
    if any(bad in s for bad in ("..", "!!", "??", " ,", " .", " ?", " !", " ;", " :", " )", "( ", " '", "' ", " - ")):
        return False
    # Reject repeated consecutive words (e.g. "does it ... does it" / typo duplicates)
    if re.search(r"\b([a-z]+)\s+\1\b", s, re.I):
        return False
    # Reject likely sentence fragments (must contain a common finite verb/auxiliary or verb ending)
    if not re.search(r"\b(is|are|was|were|be|been|has|have|had|do|does|did|can|could|will|would|shall|should|may|might|must|became|made|used|took|gave|found|known|shown|created|built|developed|provides|includes|allows|uses|requires|contains|offers|means|helps|works|runs|supports|enables|makes|shows|describes|explains|represents|consists|depends|remains|appears|becomes|continues|follows|holds|keeps|leads|moves|needs|plays|produces|reduces|refers|serves|sets|starts|tends|tries|turns|wants|writes|[a-z]{4,}ed)\b", s, re.I):
        return False
    return True


def map_conll14_essays(m2_sents: list) -> list[str]:
    """Assign each CoNLL-2014 sentence to its exact essay nid from official-2014.0.sgml."""
    sgml = (RAW / "conll14st-test-data/noalt/official-2014.0.sgml").read_text(encoding="utf-8")
    docs = re.findall(r'<DOC nid="(\d+)">(.*?)</DOC>', sgml, flags=re.S)
    doc_norms = []
    for nid, body in docs:
        plain = re.sub(r"<[^>]+>", " ", body)
        plain = re.sub(r"[^a-z0-9]+", "", plain.lower())
        doc_norms.append((f"conll_essay_{nid}", plain))

    cluster_ids = []
    cur_doc = 0
    for s in m2_sents:
        key = re.sub(r"[^a-z0-9]+", "", s.orig_detok.lower())[:35]
        matched = False
        # Search forward from current doc first (essays are ordered sequentially)
        for d_idx in range(cur_doc, min(cur_doc + 3, len(doc_norms))):
            if key and key in doc_norms[d_idx][1]:
                cur_doc = d_idx
                cluster_ids.append(doc_norms[d_idx][0])
                matched = True
                break
        if not matched:
            # Global fallback
            for d_idx, (nid, dplain) in enumerate(doc_norms):
                if key and key in dplain:
                    cur_doc = d_idx
                    cluster_ids.append(nid)
                    matched = True
                    break
        if not matched:
            cluster_ids.append(doc_norms[cur_doc][0])
    return cluster_ids


def build_m2_from_pairs(pairs: list[dict], out_m2: pathlib.Path) -> None:
    """Build gold ERRANT M2 file from detokenized (x, y_gold) pairs using `errant_parallel -tok`."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p_orig = pathlib.Path(td) / "orig.txt"
        p_cor = pathlib.Path(td) / "cor.txt"
        p_orig.write_text("\n".join(r["x"] for r in pairs) + "\n", encoding="utf-8")
        p_cor.write_text("\n".join(r["y_gold"] for r in pairs) + "\n", encoding="utf-8")
        subprocess.run(
            [
                str(ERRANT_BIN / "errant_parallel"),
                "-orig",
                str(p_orig),
                "-cor",
                str(p_cor),
                "-out",
                str(out_m2),
                "-tok",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def collect_clean_ame_corpora(rng: random.Random) -> dict[str, list[dict]]:
    """Stream clean native AmE sentences grouped by document from FineWeb-Edu, WikiText-103, and Dolly-15k."""
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")

    # 1. Dolly-15k (US business / email / general instructional prose)
    print("Loading databricks/databricks-dolly-15k...")
    dolly_ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    dolly_docs: list[tuple[str, list[str]]] = []
    for idx, row in enumerate(dolly_ds):
        # Use responses from well-edited factual/business/QA categories
        if row.get("category") not in {"summarization", "information_extraction", "closed_qa", "general_qa", "open_qa", "classification"}:
            continue
        txt = (row.get("response") or "").strip()
        if not txt or len(txt) < 50:
            continue
        sents = []
        for para in txt.split("\n"):
            para = para.strip()
            if not para:
                continue
            for sent in nlp(para).sents:
                s = normalize_lenient(sent.text)
                if clean_sentence_ok(s):
                    sents.append(s)
        if sents:
            dolly_docs.append((f"dolly_{idx}", sents))
    rng.shuffle(dolly_docs)
    print(f"  Dolly-15k valid docs: {len(dolly_docs)}, sents: {sum(len(s) for _, s in dolly_docs)}")

    # 2. WikiText-103 (encyclopedic / formal essay prose)
    print("Streaming Salesforce/wikitext (wikitext-103-raw-v1)...")
    wiki_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    wiki_docs: list[tuple[str, list[str]]] = []
    cur_doc_sents: list[str] = []
    doc_counter = 0
    for row in wiki_ds:
        line = (row.get("text") or "").strip()
        if line.startswith("= ") and not line.startswith("= = "):
            if cur_doc_sents:
                wiki_docs.append((f"wiki_{doc_counter}", cur_doc_sents))
                doc_counter += 1
                cur_doc_sents = []
                if doc_counter >= 3500:
                    break
            continue
        if not line or line.startswith("=") or len(line) < 60:
            continue
        # Clean WikiText spacing artifacts around punctuation before splitting
        line_clean = re.sub(r"\s+([.,!?;:])", r"\1", line)
        line_clean = line_clean.replace(" ( ", " (").replace(" ) ", ") ").replace(" 's", "'s")
        for sent in nlp(line_clean).sents:
            s = normalize_lenient(sent.text)
            if clean_sentence_ok(s) and len(cur_doc_sents) < 8:
                cur_doc_sents.append(s)
    if cur_doc_sents and doc_counter < 3500:
        wiki_docs.append((f"wiki_{doc_counter}", cur_doc_sents))
    rng.shuffle(wiki_docs)
    print(f"  WikiText-103 valid docs: {len(wiki_docs)}, sents: {sum(len(s) for _, s in wiki_docs)}")

    # 3. FineWeb-Edu sample-10BT (high-quality technical/educational AmE prose)
    print("Streaming HuggingFaceFW/fineweb-edu (sample-10BT)...")
    fw_ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    fw_docs: list[tuple[str, list[str]]] = []
    seen_fw = 0
    for row in fw_ds:
        seen_fw += 1
        if seen_fw > 25000 or len(fw_docs) >= 6000:
            break
        if row.get("int_score", 0) < 4:
            continue
        txt = row.get("text") or ""
        if has_bre_marker(txt[:1500]):
            # Skip British-authored documents entirely to ensure pure native AmE
            continue
        sents = []
        for para in txt.split("\n")[:15]:
            para = para.strip()
            if len(para) < 55 or len(para) > 1200:
                continue
            for sent in nlp(para).sents:
                s = normalize_lenient(sent.text)
                if clean_sentence_ok(s):
                    sents.append(s)
                if len(sents) >= 6:
                    break
            if len(sents) >= 6:
                break
        if sents:
            fw_docs.append((f"fineweb_{row.get('id', seen_fw)}", sents))
    rng.shuffle(fw_docs)
    print(f"  FineWeb-Edu valid docs: {len(fw_docs)}, sents: {sum(len(s) for _, s in fw_docs)}")

    return {"dolly": dolly_docs, "wiki": wiki_docs, "fineweb": fw_docs}


def take_from_docs(
    docs: list[tuple[str, list[str]]],
    register: str,
    source_name: str,
    n_target: int,
    max_per_doc: int = 2,
) -> tuple[list[dict], list[tuple[str, list[str]]]]:
    """Consume documents strictly without splitting a document across splits."""
    rows: list[dict] = []
    used_idx = 0
    for idx, (doc_id, sents) in enumerate(docs):
        used_idx = idx + 1
        for s_i, s in enumerate(sents[:max_per_doc]):
            rows.append(
                {
                    "id": f"{doc_id}_s{s_i}",
                    "doc_id": doc_id,
                    "source": source_name,
                    "register": register,
                    "text": s,
                }
            )
            if len(rows) >= n_target:
                break
        if len(rows) >= n_target:
            break
    return rows, docs[used_idx:]


def main():
    rng = random.Random(SEED)
    OUT_EVAL.mkdir(parents=True, exist_ok=True)
    OUT_TRAIN.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. CoNLL-2014 held-out test set
    # ------------------------------------------------------------------
    print("Preparing CoNLL-2014 held-out test set...")
    conll_m2 = RAW / "conll14st-test-data/noalt/official-2014.combined.m2"
    conll_sents = parse_m2_file(conll_m2)
    conll_clusters = map_conll14_essays(conll_sents)
    conll_rows = []
    for s, cid in zip(conll_sents, conll_clusters):
        conll_rows.append(
            {
                "index": s.index,
                "doc_id": cid,
                "x": s.orig_detok,
                "x_pretok": s.orig_pretok,
                "y_gold": s.gold_detok,
                "is_clean_coder0": s.is_clean_coder0,
                "is_clean_all_coders": s.is_clean_all_coders,
                "has_bre_marker": has_bre_marker(s.orig_detok) or has_bre_marker(s.gold_detok),
            }
        )
    write_jsonl(OUT_EVAL / "conll2014_test.jsonl", conll_rows)
    print(
        f"  CoNLL-2014: {len(conll_rows)} sents, {len(set(conll_clusters))} essays, "
        f"AmE-compatible: {sum(not r['has_bre_marker'] for r in conll_rows)}"
    )

    # ------------------------------------------------------------------
    # 2. W&I+LOCNESS dev held-out benchmark
    # ------------------------------------------------------------------
    print("Preparing W&I+LOCNESS dev held-out benchmark...")
    wi_dev_m2 = RAW / "wi+locness/m2/ABCN.dev.gold.bea19.m2"
    wi_dev_sents = parse_m2_file(wi_dev_m2)
    # Approximate document grouping using 20-sent blocks if exact doc id unavailable,
    # or map from A/B/C/N.dev.json. Let's map cleanly by exact sentence-count per doc?
    # Better: use the official split sizes (A, B, C, N) + essay matching from json!
    wi_dev_docs = []
    for sub in ["A", "B", "C", "N"]:
        with open(RAW / f"wi+locness/json/{sub}.dev.json", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                plain = re.sub(r"[^a-z0-9]+", "", d["text"].lower())
                wi_dev_docs.append((f"wi_dev_{sub}_{d['id']}", sub, plain))
    wi_dev_rows = []
    cur = 0
    for s in wi_dev_sents:
        key = re.sub(r"[^a-z0-9]+", "", s.orig_detok.lower())[:30]
        did, cefr_grp = wi_dev_docs[cur][0], wi_dev_docs[cur][1]
        for j in range(cur, min(cur + 4, len(wi_dev_docs))):
            if key and key in wi_dev_docs[j][2]:
                cur = j
                did, cefr_grp = wi_dev_docs[j][0], wi_dev_docs[j][1]
                break
        wi_dev_rows.append(
            {
                "index": s.index,
                "doc_id": did,
                "cefr_group": cefr_grp,
                "x": s.orig_detok,
                "x_pretok": s.orig_pretok,
                "y_gold": s.gold_detok,
                "is_clean_coder0": s.is_clean_coder0,
                "has_bre_marker": has_bre_marker(s.orig_detok) or has_bre_marker(s.gold_detok),
            }
        )
    write_jsonl(OUT_EVAL / "wi_dev.jsonl", wi_dev_rows)
    print(
        f"  W&I dev: {len(wi_dev_rows)} sents, {len(set(r['doc_id'] for r in wi_dev_rows))} docs, "
        f"AmE-compatible: {sum(not r['has_bre_marker'] for r in wi_dev_rows)}"
    )

    # ------------------------------------------------------------------
    # 3. FCE Portuguese-L1 held-out authentic benchmark (20 docs) + FCE val + FCE train
    # ------------------------------------------------------------------
    print("Preparing FCE splits (holding out 20 authentic PT-L1 scripts)...")
    fce_train_all = list(extract_pairs_from_bea_json(RAW / "fce/json/fce.train.json", "fce_train"))
    fce_dev_all = list(extract_pairs_from_bea_json(RAW / "fce/json/fce.dev.json", "fce_dev"))
    fce_test_all = list(extract_pairs_from_bea_json(RAW / "fce/json/fce.test.json", "fce_test"))

    pt_train_docs = sorted(set(r["doc_id"] for r in fce_train_all if r["l1"] == "pt"))
    rng.shuffle(pt_train_docs)
    heldout_pt_train_docs = set(pt_train_docs[:16])  # + 2 dev + 2 test = 20 authentic PT-L1 docs!

    fce_pt_test_rows = []
    for r in fce_dev_all + fce_test_all:
        if r["l1"] == "pt":
            fce_pt_test_rows.append(r)
    for r in fce_train_all:
        if r["doc_id"] in heldout_pt_train_docs:
            fce_pt_test_rows.append(r)

    # Filter out trivial header/date lines (<4 words) and track BrE flag
    fce_pt_clean = []
    for idx, r in enumerate(fce_pt_test_rows):
        if len(r["x"].split()) < 5:
            continue
        fce_pt_clean.append(
            {
                "index": len(fce_pt_clean),
                "doc_id": r["doc_id"],
                "source": r["source"],
                "l1": "pt",
                "x": r["x"],
                "y_gold": r["y_chosen"],
                "is_clean": r["is_clean"],
                "has_bre_marker": has_bre_marker(r["x"]) or has_bre_marker(r["y_chosen"]),
            }
        )
    write_jsonl(OUT_EVAL / "fce_pt_test.jsonl", fce_pt_clean)
    build_m2_from_pairs(fce_pt_clean, OUT_EVAL / "fce_pt_test.m2")
    print(
        f"  FCE PT-L1 held-out test: {len(fce_pt_clean)} sents across "
        f"{len(set(r['doc_id'] for r in fce_pt_clean))} authentic PT-L1 docs, "
        f"AmE-compatible: {sum(not r['has_bre_marker'] for r in fce_pt_clean)}"
    )

    # FCE dev validation split (excluding PT docs held out above and BrE markers)
    fce_val_rows = [
        {
            "index": i,
            "doc_id": r["doc_id"],
            "x": r["x"],
            "y_gold": r["y_chosen"],
            "is_clean": r["is_clean"],
        }
        for i, r in enumerate(
            [
                r
                for r in fce_dev_all
                if r["l1"] != "pt"
                and len(r["x"].split()) >= 5
                and not has_bre_marker(r["x"])
                and not has_bre_marker(r["y_chosen"])
            ]
        )
    ]
    write_jsonl(OUT_EVAL / "fce_dev_val.jsonl", fce_val_rows)
    build_m2_from_pairs(fce_val_rows, OUT_EVAL / "fce_dev_val.m2")
    print(f"  FCE dev val (AmE-filtered, non-PT): {len(fce_val_rows)} sents")

    # ------------------------------------------------------------------
    # 4. Stream Clean Native AmE Corpora & Allocate Strictly Disjoint Splits
    # ------------------------------------------------------------------
    ame_pools = collect_clean_ame_corpora(rng)

    # 4a. Held-out Clean Native AmE FPR Test Set (N = 1,200: 400 tech/edu, 400 wiki/essay, 400 dolly/business)
    fpr_fw, ame_pools["fineweb"] = take_from_docs(ame_pools["fineweb"], "technical", "fineweb_edu", 400, max_per_doc=1)
    fpr_wk, ame_pools["wiki"] = take_from_docs(ame_pools["wiki"], "essay", "wikitext_103", 400, max_per_doc=1)
    fpr_dl, ame_pools["dolly"] = take_from_docs(ame_pools["dolly"], "business", "dolly_15k", 400, max_per_doc=1)
    clean_fpr_test = fpr_fw + fpr_wk + fpr_dl
    rng.shuffle(clean_fpr_test)
    for i, r in enumerate(clean_fpr_test):
        r["index"] = i
        r["x"] = r["text"]
        r["y_gold"] = r["text"]
    write_jsonl(OUT_EVAL / "clean_ame_fpr_test.jsonl", clean_fpr_test)
    print(f"  Clean Native AmE FPR test: {len(clean_fpr_test)} sents (tech/essay/business = 400/400/400)")

    # 4b. Track C Clean Calibration Split (N = 2,000, strictly disjoint docs)
    cal_fw, ame_pools["fineweb"] = take_from_docs(ame_pools["fineweb"], "technical", "fineweb_edu", 700, max_per_doc=1)
    cal_wk, ame_pools["wiki"] = take_from_docs(ame_pools["wiki"], "essay", "wikitext_103", 650, max_per_doc=1)
    cal_dl, ame_pools["dolly"] = take_from_docs(ame_pools["dolly"], "business", "dolly_15k", 650, max_per_doc=1)
    clean_cal = cal_fw + cal_wk + cal_dl
    rng.shuffle(clean_cal)
    for i, r in enumerate(clean_cal):
        r["index"] = i
        r["x"] = r["text"]
        r["y_gold"] = r["text"]
    write_jsonl(OUT_EVAL / "clean_ame_cal.jsonl", clean_cal)
    print(f"  Clean Native AmE Calibration set (Track C): {len(clean_cal)} sents")

    # 4c. Held-out PT-EN Calque Test Set (Zero teacher bias! 18 curated seeds + ~282 backward real-AmE docs)
    # Split the 36 Iris verified seed triplets cleanly: index 0,2,4... -> 18 few-shot anchors for synthesis,
    # index 1,3,5... -> 18 held-out curated test sentences (NEVER seen in prompts or train!).
    fewshot_anchors = []
    heldout_seed_calques = []
    for i, trip in enumerate(SEED_TRIPLETS):
        rec = {
            "category": trip.category,
            "register": trip.register,
            "x": trip.x,
            "y_gold": trip.y_chosen,
            "y_rejected_ref": trip.y_rejected,
            "source": "iris_verified_seed",
            "doc_id": f"seed_triplet_{i}",
        }
        if i % 2 == 0:
            fewshot_anchors.append(rec)
        else:
            heldout_seed_calques.append(rec)
    write_jsonl(OUT_TRAIN / "fewshot_anchors_18.jsonl", fewshot_anchors)

    # Pull held-out real AmE documents for deterministic backward-corrupted PT-EN calque test
    eval_calque_candidates, ame_pools["fineweb"] = take_from_docs(ame_pools["fineweb"], "technical", "fineweb_edu", 1200, max_per_doc=2)
    eval_calque_wk, ame_pools["wiki"] = take_from_docs(ame_pools["wiki"], "essay", "wikitext_103", 1000, max_per_doc=2)
    eval_calque_dl, ame_pools["dolly"] = take_from_docs(ame_pools["dolly"], "business", "dolly_15k", 1000, max_per_doc=2)
    all_eval_cand = eval_calque_candidates + eval_calque_wk + eval_calque_dl
    rng.shuffle(all_eval_cand)

    bw_eval_calques = []
    cat_counts_eval: Counter = Counter()
    used_eval_docs = set()
    for row in all_eval_cand:
        if row["doc_id"] in used_eval_docs:
            continue
        res = apply_backward_corruption(row["text"], rng, max_edits=2)
        if res is None:
            continue
        corrupted, cats = res
        primary_cat = cats[0]
        if cat_counts_eval[primary_cat] >= 30:
            continue
        used_eval_docs.add(row["doc_id"])
        cat_counts_eval[primary_cat] += 1
        bw_eval_calques.append(
            {
                "category": primary_cat,
                "categories": cats,
                "register": row["register"],
                "x": corrupted,
                "y_gold": row["text"],
                "source": f"backward_{row['source']}",
                "doc_id": row["doc_id"],
            }
        )
        if len(bw_eval_calques) >= 300:
            break

    pt_en_calque_test = heldout_seed_calques + bw_eval_calques
    for i, r in enumerate(pt_en_calque_test):
        r["index"] = i
    write_jsonl(OUT_EVAL / "pt_en_calque_test.jsonl", pt_en_calque_test)
    build_m2_from_pairs(pt_en_calque_test, OUT_EVAL / "pt_en_calque_test.m2")
    print(
        f"  PT-EN Calque held-out test: {len(pt_en_calque_test)} sents "
        f"(18 curated seeds + {len(bw_eval_calques)} backward real-AmE; categories={len(set(r['category'] for r in pt_en_calque_test))})"
    )

    # 4d. 200-example Teacher Pilot Set (for Colab H100 teacher selection before full synthesis!)
    # 100 FCE dev val (non-PT, AmE) + 36 curated calque triplets (for pilot diagnostics only) + 64 clean AmE from cal
    pilot_rows = []
    for r in fce_val_rows[:100]:
        pilot_rows.append({"subset": "gec_val", "x": r["x"], "y_gold": r["y_gold"]})
    for t in SEED_TRIPLETS:
        pilot_rows.append({"subset": "pt_calque_seed", "category": t.category, "x": t.x, "y_gold": t.y_chosen})
    for r in clean_cal[:64]:
        pilot_rows.append({"subset": "clean_ame", "x": r["x"], "y_gold": r["x"]})
    write_jsonl(OUT_EVAL / "pilot_200.jsonl", pilot_rows)
    print(f"  Teacher Pilot set: {len(pilot_rows)} sents (100 GEC + 36 calque + 64 clean AmE)")

    # ------------------------------------------------------------------
    # 5. Build 13-gram Decontamination Index from ALL Held-Out Eval Sets
    # ------------------------------------------------------------------
    eval_texts = (
        [r["x"] for r in conll_rows] + [r["y_gold"] for r in conll_rows]
        + [r["x"] for r in wi_dev_rows] + [r["y_gold"] for r in wi_dev_rows]
        + [r["x"] for r in fce_pt_clean] + [r["y_gold"] for r in fce_pt_clean]
        + [r["x"] for r in fce_val_rows] + [r["y_gold"] for r in fce_val_rows]
        + [r["x"] for r in pt_en_calque_test] + [r["y_gold"] for r in pt_en_calque_test]
        + [r["x"] for r in clean_fpr_test]
        + [r["x"] for r in clean_cal]
    )
    eval_ngrams = build_ngram_index(eval_texts, n=13)
    print(f"Built 13-gram decontamination index: {len(eval_ngrams):,} n-grams")

    # ------------------------------------------------------------------
    # 6. Build Training Pools (W&I train + FCE train + Clean AmE seeds + Backward Calques)
    # ------------------------------------------------------------------
    print("Extracting W&I train (A+B+C) from JSON (AmE-filtered & decontaminated)...")
    wi_train_rows = []
    wi_bre_dropped = 0
    wi_decontam_dropped = 0
    for sub in ["A", "B", "C"]:
        for r in extract_pairs_from_bea_json(RAW / f"wi+locness/json/{sub}.train.json", f"wi_train_{sub}"):
            wlen = len(r["x"].split())
            if wlen < 4 or wlen > 80:
                continue
            if has_bre_marker(r["x"]) or has_bre_marker(r["y_chosen"]):
                wi_bre_dropped += 1
                continue
            if is_contaminated(r["x"], eval_ngrams) or is_contaminated(r["y_chosen"], eval_ngrams):
                wi_decontam_dropped += 1
                continue
            wi_train_rows.append(r)
    write_jsonl(OUT_TRAIN / "wi_train_ame.jsonl", wi_train_rows)
    print(
        f"  W&I train AmE: {len(wi_train_rows)} pairs "
        f"(clean={sum(r['is_clean'] for r in wi_train_rows)}, BrE_drop={wi_bre_dropped}, decontam_drop={wi_decontam_dropped})"
    )

    print("Filtering FCE train (excluding 16 held-out PT docs, BrE-filtered & decontaminated)...")
    fce_train_rows = []
    fce_bre_dropped = 0
    fce_decontam_dropped = 0
    for r in fce_train_all:
        if r["doc_id"] in heldout_pt_train_docs:
            continue
        wlen = len(r["x"].split())
        if wlen < 4 or wlen > 80:
            continue
        if has_bre_marker(r["x"]) or has_bre_marker(r["y_chosen"]):
            fce_bre_dropped += 1
            continue
        if is_contaminated(r["x"], eval_ngrams) or is_contaminated(r["y_chosen"], eval_ngrams):
            fce_decontam_dropped += 1
            continue
        fce_train_rows.append(r)
    write_jsonl(OUT_TRAIN / "fce_train_ame.jsonl", fce_train_rows)
    print(
        f"  FCE train AmE: {len(fce_train_rows)} pairs "
        f"(clean={sum(r['is_clean'] for r in fce_train_rows)}, pt_L1={sum(r['l1']=='pt' for r in fce_train_rows)}, "
        f"BrE_drop={fce_bre_dropped}, decontam_drop={fce_decontam_dropped})"
    )

    # Clean native AmE training seeds from remaining unused docs
    tr_fw, _ = take_from_docs(ame_pools["fineweb"], "technical", "fineweb_edu", 18000, max_per_doc=4)
    tr_wk, _ = take_from_docs(ame_pools["wiki"], "essay", "wikitext_103", 12000, max_per_doc=4)
    tr_dl, _ = take_from_docs(ame_pools["dolly"], "business", "dolly_15k", 15000, max_per_doc=3)
    train_ame_all = [
        r for r in (tr_fw + tr_wk + tr_dl) if not is_contaminated(r["text"], eval_ngrams)
    ]
    rng.shuffle(train_ame_all)
    write_jsonl(OUT_TRAIN / "clean_ame_seeds_train.jsonl", train_ame_all)
    print(f"  Clean AmE training seeds: {len(train_ame_all):,} sents")

    # Deterministic backward-corrupted PT-EN calques from clean AmE train seeds (up to 12,000)
    bw_train = []
    bw_cat_counts: Counter = Counter()
    doc_perturb_counts: Counter = Counter()
    use_extended_calques = os.environ.get("PASQ_EXTENDED_CALQUES", "0") == "1"
    if use_extended_calques:
        print("  Using EXTENDED_BACKWARD_RULES for training pool backward calques")
    for row in train_ame_all:
        if doc_perturb_counts[row["doc_id"]] >= 3:
            continue
        res = apply_backward_corruption(
            row["text"], rng, max_edits=2, include_extended=use_extended_calques
        )
        if res is None:
            continue
        corrupted, cats = res
        primary_cat = cats[0]
        if bw_cat_counts[primary_cat] >= 1200:
            continue
        doc_perturb_counts[row["doc_id"]] += 1
        bw_cat_counts[primary_cat] += 1
        bw_train.append(
            {
                "id": f"bw_{row['id']}",
                "doc_id": row["doc_id"],
                "source": f"backward_rule_{row['source']}",
                "register": row["register"],
                "category": primary_cat,
                "categories": cats,
                "x": corrupted,
                "y_chosen": row["text"],
                "is_clean": False,
            }
        )
        if len(bw_train) >= 10000:
            break
    write_jsonl(OUT_TRAIN / "backward_calque_train.jsonl", bw_train)
    print(f"  Deterministic backward PT-EN calques (train): {len(bw_train):,} pairs")
    for k, v in bw_cat_counts.most_common():
        print(f"    {k:34s}: {v}")

    # Save summary manifest
    manifest = {
        "eval": {
            "conll2014_test": len(conll_rows),
            "wi_dev": len(wi_dev_rows),
            "fce_pt_test": len(fce_pt_clean),
            "fce_dev_val": len(fce_val_rows),
            "pt_en_calque_test": len(pt_en_calque_test),
            "clean_ame_fpr_test": len(clean_fpr_test),
            "clean_ame_cal": len(clean_cal),
            "pilot_200": len(pilot_rows),
        },
        "train_pools": {
            "wi_train_ame": len(wi_train_rows),
            "fce_train_ame": len(fce_train_rows),
            "clean_ame_seeds_train": len(train_ame_all),
            "backward_calque_train": len(bw_train),
            "backward_category_counts": dict(bw_cat_counts),
        },
    }
    (ROOT / "data/processed/corpora_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print("Done! Saved manifest to data/processed/corpora_manifest.json")


if __name__ == "__main__":
    main()
