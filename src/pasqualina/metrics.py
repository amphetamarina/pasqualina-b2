"""Phase 3 non-negotiable evaluation metrics: ERRANT F0.5, Clean FPR + Wilson CI,
token-level Levenshtein minimalism, cluster bootstrap CIs, and unit economics."""

import math
import pathlib
import re
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from rapidfuzz.distance import Levenshtein

from pasqualina.m2_utils import parse_m2_file
from pasqualina.tokenization import (
    align_retokenize,
    normalize_lenient,
    normalize_strict,
    spacy_tokens,
)


@dataclass
class ErrantResult:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f05: float
    ci_low: float | None = None
    ci_high: float | None = None


def compute_prf05(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = 1.0 if (tp + fp) == 0 else tp / (tp + fp)
    rec = 0.0 if (tp + fn) == 0 else tp / (tp + fn)
    f05 = 0.0 if (0.25 * prec + rec) == 0 else (1.25 * prec * rec) / (0.25 * prec + rec)
    return prec, rec, f05


def _parse_errant_stdout(stdout: str) -> tuple[int, int, int, float, float, float]:
    for line in stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 6 and parts[0].isdigit():
            tp, fp, fn = int(parts[0]), int(parts[1]), int(parts[2])
            prec, rec, f05 = compute_prf05(tp, fp, fn)
            return tp, fp, fn, prec, rec, f05
    raise ValueError(f"Could not parse errant_compare output:\n{stdout}")


def evaluate_errant_m2(
    ref_m2_path: str | pathlib.Path,
    pred_detok_list: Sequence[str],
    errant_bin_dir: str | pathlib.Path = "/work/pasquialina-new/.venv/bin",
    keep_indices: Sequence[int] | None = None,
    cluster_ids: Sequence[str] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> ErrantResult:
    """Run ERRANT 3.0.2 span-based correction scoring on detokenized model predictions.

    Uses alignment-preserving retokenization to eliminate spurious spaCy 3.8 vs
    BEA-19/CoNLL-14 punctuation/hyphen diffs.
    """
    ref_sents = parse_m2_file(ref_m2_path)
    assert len(pred_detok_list) == len(ref_sents), (
        f"Prediction count {len(pred_detok_list)} != M2 sentences {len(ref_sents)}"
    )

    if keep_indices is not None:
        idx_set = set(keep_indices)
        sel_sents = [s for s in ref_sents if s.index in idx_set]
        sel_preds = [pred_detok_list[s.index] for s in sel_sents]
        sel_clusters = [cluster_ids[s.index] for s in sel_sents] if cluster_ids is not None else None
    else:
        sel_sents = ref_sents
        sel_preds = list(pred_detok_list)
        sel_clusters = list(cluster_ids) if cluster_ids is not None else None

    orig_pretoks = [s.orig_pretok for s in sel_sents]
    cor_retoks = [
        align_retokenize(s.orig_pretok, s.orig_detok, pred)
        for s, pred in zip(sel_sents, sel_preds)
    ]

    errant_parallel = str(pathlib.Path(errant_bin_dir) / "errant_parallel")
    errant_compare = str(pathlib.Path(errant_bin_dir) / "errant_compare")

    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)
        p_orig = td_path / "orig.txt"
        p_cor = td_path / "cor.txt"
        p_hyp = td_path / "hyp.m2"
        p_ref = td_path / "ref.m2"

        p_orig.write_text("\n".join(orig_pretoks) + "\n", encoding="utf-8")
        p_cor.write_text("\n".join(cor_retoks) + "\n", encoding="utf-8")
        p_ref.write_text(
            "\n\n".join(s.raw_block for s in sel_sents) + "\n", encoding="utf-8"
        )

        subprocess.run(
            [errant_parallel, "-orig", str(p_orig), "-cor", str(p_cor), "-out", str(p_hyp)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        res = subprocess.run(
            [errant_compare, "-hyp", str(p_hyp), "-ref", str(p_ref)],
            capture_output=True,
            text=True,
            check=True,
        )
        tp, fp, fn, prec, rec, f05 = _parse_errant_stdout(res.stdout)

        ci_low, ci_high = None, None
        if n_bootstrap > 0:
            # Compute per-sentence (tp, fp, fn) via verbose errant_compare -v for fast exact bootstrap
            res_v = subprocess.run(
                [errant_compare, "-hyp", str(p_hyp), "-ref", str(p_ref), "-v"],
                capture_output=True,
                text=True,
                check=True,
            )
            per_sent = _parse_verbose_sent_counts(res_v.stdout, len(sel_sents))
            if per_sent is not None:
                ci_low, ci_high = cluster_bootstrap_f05(
                    per_sent,
                    clusters=sel_clusters,
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                )

    return ErrantResult(tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f05=f05, ci_low=ci_low, ci_high=ci_high)


def evaluate_errant_m2_with_slices(
    ref_m2_path: str | pathlib.Path,
    pred_detok_list: Sequence[str],
    slices: dict[str, Sequence[int] | None],
    errant_bin_dir: str | pathlib.Path = "/work/pasquialina-new/.venv/bin",
    cluster_ids: Sequence[str] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, ErrantResult]:
    """Run ERRANT 3.0.2 ONCE on the full M2 file and compute exact metrics + bootstrap CIs
    for arbitrary sentence index slices (e.g. full and AmE-compatible) via additive local counts."""
    ref_sents = parse_m2_file(ref_m2_path)
    assert len(pred_detok_list) == len(ref_sents), (
        f"Prediction count {len(pred_detok_list)} != M2 sentences {len(ref_sents)}"
    )
    orig_pretoks = [s.orig_pretok for s in ref_sents]
    cor_retoks = [
        align_retokenize(s.orig_pretok, s.orig_detok, pred)
        for s, pred in zip(ref_sents, pred_detok_list)
    ]
    errant_parallel = str(pathlib.Path(errant_bin_dir) / "errant_parallel")
    errant_compare = str(pathlib.Path(errant_bin_dir) / "errant_compare")

    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)
        p_orig = td_path / "orig.txt"
        p_cor = td_path / "cor.txt"
        p_hyp = td_path / "hyp.m2"
        p_ref = td_path / "ref.m2"

        p_orig.write_text("\n".join(orig_pretoks) + "\n", encoding="utf-8")
        p_cor.write_text("\n".join(cor_retoks) + "\n", encoding="utf-8")
        p_ref.write_text("\n\n".join(s.raw_block for s in ref_sents) + "\n", encoding="utf-8")

        subprocess.run(
            [errant_parallel, "-orig", str(p_orig), "-cor", str(p_cor), "-out", str(p_hyp)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        res_v = subprocess.run(
            [errant_compare, "-hyp", str(p_hyp), "-ref", str(p_ref), "-v"],
            capture_output=True,
            text=True,
            check=True,
        )
        per_sent = _parse_verbose_sent_counts(res_v.stdout, len(ref_sents))
        assert per_sent is not None, f"Failed to parse per-sentence counts for {ref_m2_path}"

    out: dict[str, ErrantResult] = {}
    for name, keep_indices in slices.items():
        if keep_indices is None:
            sel_counts = per_sent
            sel_clusters = list(cluster_ids) if cluster_ids is not None else None
        else:
            sel_counts = [per_sent[i] for i in keep_indices]
            sel_clusters = [cluster_ids[i] for i in keep_indices] if cluster_ids is not None else None
        tp = sum(c[0] for c in sel_counts)
        fp = sum(c[1] for c in sel_counts)
        fn = sum(c[2] for c in sel_counts)
        prec, rec, f05 = compute_prf05(tp, fp, fn)
        ci_low, ci_high = (None, None)
        if n_bootstrap > 0:
            ci_low, ci_high = cluster_bootstrap_f05(
                sel_counts, clusters=sel_clusters, n_bootstrap=n_bootstrap, seed=seed
            )
        out[name] = ErrantResult(tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f05=f05, ci_low=ci_low, ci_high=ci_high)
    return out


def _parse_verbose_sent_counts(verbose_out: str, n_sents: int) -> list[tuple[int, int, int]] | None:
    """Parse exact chosen-annotator per-sentence (tp, fp, fn) from ERRANT 3.0.2 `errant_compare -v`."""
    cand: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    chosen: dict[int, tuple[int, int, int]] = {}
    cur_key: tuple[int, int, int] | None = None
    re_hdr = re.compile(r"^SENTENCE\s+(\d+)\s+-\s+HYP\s+(\d+)\s+-\s+REF\s+(\d+)")
    re_loc = re.compile(r"^Local TP/FP/FN\s*:\s*(\d+)\s+(\d+)\s+(\d+)")
    re_chs = re.compile(r"^\^\^\s+HYP\s+(\d+),\s+REF\s+(\d+)\s+chosen for sentence\s+(\d+)")
    for line in verbose_out.splitlines():
        m = re_hdr.match(line)
        if m:
            cur_key = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
            continue
        m = re_loc.match(line)
        if m and cur_key is not None:
            cand[cur_key] = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
            continue
        m = re_chs.match(line)
        if m:
            h_id, r_id, s_id = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if (s_id, h_id, r_id) in cand:
                chosen[s_id] = cand[(s_id, h_id, r_id)]
    if len(chosen) == n_sents:
        return [chosen[i] for i in range(n_sents)]
    return None


def cluster_bootstrap_f05(
    per_sent_counts: Sequence[tuple[int, int, int]],
    clusters: Sequence[str] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Cluster-level bootstrap 95% CI for F0.5."""
    rng = np.random.default_rng(seed)
    if clusters is None:
        arr = np.array(per_sent_counts, dtype=np.int64)
        n = len(arr)
        scores = np.empty(n_bootstrap, dtype=np.float64)
        for b in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            s = arr[idx].sum(axis=0)
            scores[b] = compute_prf05(int(s[0]), int(s[1]), int(s[2]))[2]
    else:
        cluster_map: dict[str, list[tuple[int, int, int]]] = {}
        for cnt, cid in zip(per_sent_counts, clusters):
            cluster_map.setdefault(cid, []).append(cnt)
        cluster_sums = np.array(
            [np.sum(v, axis=0) for v in cluster_map.values()], dtype=np.int64
        )
        m = len(cluster_sums)
        scores = np.empty(n_bootstrap, dtype=np.float64)
        for b in range(n_bootstrap):
            idx = rng.integers(0, m, size=m)
            s = cluster_sums[idx].sum(axis=0)
            scores[b] = compute_prf05(int(s[0]), int(s[1]), int(s[2]))[2]
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def compute_clean_fpr(
    clean_inputs: Sequence[str],
    predictions: Sequence[str],
) -> dict:
    """Compute strict NFC exact-match and lenient whitespace/quote Clean FPR + Wilson 95% CI."""
    assert len(clean_inputs) == len(predictions)
    n = len(clean_inputs)
    strict_mod = 0
    lenient_mod = 0
    mod_tok_dists = []
    for x, y in zip(clean_inputs, predictions):
        sx, sy = normalize_strict(x), normalize_strict(y)
        if sx != sy:
            strict_mod += 1
            mod_tok_dists.append(Levenshtein.distance(spacy_tokens(sx), spacy_tokens(sy)))
        if normalize_lenient(x) != normalize_lenient(y):
            lenient_mod += 1
    strict_rate = strict_mod / n if n else 0.0
    lenient_rate = lenient_mod / n if n else 0.0
    s_lo, s_hi = wilson_ci(strict_mod, n)
    l_lo, l_hi = wilson_ci(lenient_mod, n)
    return {
        "n": n,
        "strict_modified": strict_mod,
        "strict_fpr": strict_rate,
        "strict_ci95": [s_lo, s_hi],
        "lenient_modified": lenient_mod,
        "lenient_fpr": lenient_rate,
        "lenient_ci95": [l_lo, l_hi],
        "mean_tok_dist_on_modified": float(np.mean(mod_tok_dists)) if mod_tok_dists else 0.0,
    }


def compute_edit_minimalism(
    inputs: Sequence[str],
    predictions: Sequence[str],
    golds: Sequence[str] | None = None,
) -> dict:
    """Compute spaCy token-level Levenshtein edit distance on edited items & excess over gold."""
    sys_edited_d = []
    sys_edited_norm = []
    gold_edited_d = []
    gold_d = []
    excess = []

    for i, (x, y) in enumerate(zip(inputs, predictions)):
        tx = spacy_tokens(normalize_strict(x))
        ty = spacy_tokens(normalize_strict(y))
        d_xy = Levenshtein.distance(tx, ty)
        norm_xy = d_xy / max(len(tx), len(ty), 1)
        if normalize_strict(x) != normalize_strict(y):
            sys_edited_d.append(d_xy)
            sys_edited_norm.append(norm_xy)
        if golds is not None:
            g = golds[i]
            if normalize_strict(x) != normalize_strict(g):
                tg = spacy_tokens(normalize_strict(g))
                d_xg = Levenshtein.distance(tx, tg)
                gold_edited_d.append(d_xy)
                gold_d.append(d_xg)
                excess.append(d_xy - d_xg)

    out = {
        "n_total": len(inputs),
        "n_system_edited": len(sys_edited_d),
        "system_edit_rate": len(sys_edited_d) / max(len(inputs), 1),
        "mean_tok_lev_sys_edited": float(np.mean(sys_edited_d)) if sys_edited_d else 0.0,
        "median_tok_lev_sys_edited": float(np.median(sys_edited_d)) if sys_edited_d else 0.0,
        "mean_norm_tok_lev_sys_edited": float(np.mean(sys_edited_norm)) if sys_edited_norm else 0.0,
    }
    if golds is not None and gold_edited_d:
        mean_pred_ge = float(np.mean(gold_edited_d))
        mean_gold_ge = float(np.mean(gold_d))
        out.update(
            {
                "n_gold_edited": len(gold_edited_d),
                "mean_tok_lev_on_gold_edited": mean_pred_ge,
                "mean_gold_tok_lev": mean_gold_ge,
                "mean_excess_over_gold": float(np.mean(excess)),
                "ratio_to_gold": mean_pred_ge / max(mean_gold_ge, 1e-9),
            }
        )
    return out


def self_hosted_cost_per_1m_tokens(
    gpu_usd_per_hour: float,
    total_tokens_per_sec: float,
    duty_cycle: float = 0.70,
) -> float:
    """Compute $/1M mixed (prompt+completion) tokens at stated steady-state throughput."""
    effective_tps = total_tokens_per_sec * duty_cycle
    if effective_tps <= 0:
        return float("inf")
    return 1e6 * gpu_usd_per_hour / (3600.0 * effective_tps)


def api_cost_per_1m_mixed_tokens(
    p_in_per_1m: float,
    p_out_per_1m: float,
    in_to_out_ratio: float,
) -> float:
    """Compute $/1M mixed tokens given observed input:output token ratio k = N_in / N_out."""
    return (in_to_out_ratio * p_in_per_1m + p_out_per_1m) / (in_to_out_ratio + 1.0)
