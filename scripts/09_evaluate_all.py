#!/usr/bin/env python3
"""Local Phase 3 & 4 evaluation harness: computes ALL 5 non-negotiable metrics,
builds the Pareto Frontier Table, generates comparison plots, and extracts a
structured 20+ example Failure Mode Taxonomy for the Pasqualina report.

Metrics computed per model:
  1. GEC Precision / Recall / F0.5 via ERRANT 3.0.2 (with 95% cluster-bootstrap CIs)
     across: CoNLL-2014 (full & AmE-compat), W&I+LOCNESS dev (full & AmE-compat),
     FCE PT-L1 test (full & AmE-compat), and PT-EN Calque test (190 sents).
  2. Clean False Positive Rate (FPR): strict NFC + lenient + Wilson 95% CI on:
     (a) 1,200-sent Clean Native AmE FPR Test (and per-register breakdown)
     (b) 473 human-gold zero-edit LOCNESS N.dev AmE-compat native sentences
     (c) 1,569 human-gold zero-edit W&I+LOCNESS dev AmE-compat sentences
  3. Edit Minimalism: mean/median token-level Levenshtein distance on system-edited
     and gold-edited pairs + excess over gold minimal edit.
  4. Semantic Preservation: bidirectional DeBERTa-v3 NLI entailment (min & mean) +
     contradiction rates (>0.10, >0.50) from GPU NLI scoring.
  5. Unit Economics: pinned vLLM batch-1 P50/P95 latency (including Track C stratified
     P50/P95 across clean share f in {0.0, 0.3, 0.5, 0.7, 0.9, 0.95}) and $/1M mixed
     tokens (self-hosted L4 GPU at 70% duty cycle vs Dec-2026 commercial frontier APIs).
"""

import argparse
import json
import pathlib
import subprocess
import tempfile
import unicodedata
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pasqualina.dialect import has_bre_marker
from pasqualina.m2_utils import parse_m2_file
from pasqualina.metrics import (
    _parse_errant_stdout,
    _parse_verbose_sent_counts,
    api_cost_per_1m_mixed_tokens,
    cluster_bootstrap_f05,
    compute_clean_fpr,
    compute_edit_minimalism,
    evaluate_errant_m2,
    evaluate_errant_m2_with_slices,
    self_hosted_cost_per_1m_tokens,
)
from pasqualina.tokenization import normalize_strict


def load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def eval_errant_plain(
    xs: list[str],
    golds: list[str],
    preds: list[str],
    errant_bin_dir: pathlib.Path,
    n_bootstrap: int = 1000,
) -> dict:
    """ERRANT 3.0.2 scoring for detokenized plain-text test sets (PT-EN Calque test)."""
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        (td_p / "orig.txt").write_text("\n".join(xs) + "\n", encoding="utf-8")
        (td_p / "gold.txt").write_text("\n".join(golds) + "\n", encoding="utf-8")
        (td_p / "pred.txt").write_text("\n".join(preds) + "\n", encoding="utf-8")
        subprocess.run(
            [str(errant_bin_dir / "errant_parallel"), "-tok", "-orig", str(td_p / "orig.txt"), "-cor", str(td_p / "gold.txt"), "-out", str(td_p / "ref.m2")],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [str(errant_bin_dir / "errant_parallel"), "-tok", "-orig", str(td_p / "orig.txt"), "-cor", str(td_p / "pred.txt"), "-out", str(td_p / "hyp.m2")],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        out = subprocess.run(
            [str(errant_bin_dir / "errant_compare"), "-hyp", str(td_p / "hyp.m2"), "-ref", str(td_p / "ref.m2")],
            capture_output=True, text=True, check=True,
        ).stdout
        tp, fp, fn, p, r, f05 = _parse_errant_stdout(out)

        out_v = subprocess.run(
            [str(errant_bin_dir / "errant_compare"), "-hyp", str(td_p / "hyp.m2"), "-ref", str(td_p / "ref.m2"), "-v"],
            capture_output=True, text=True, check=True,
        ).stdout
        per_sent = _parse_verbose_sent_counts(out_v, len(xs))
        ci_lo, ci_hi = (None, None)
        if per_sent is not None and n_bootstrap > 0:
            ci_lo, ci_hi = cluster_bootstrap_f05(per_sent, clusters=None, n_bootstrap=n_bootstrap, seed=42)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(p, 4), "recall": round(r, 4), "f05": round(f05, 4),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)] if ci_lo is not None else None,
    }


def compute_track_c_stratified_latency(
    track_b_lat: dict,
    track_c_routing: dict,
    clean_fractions: list[float] = [0.0, 0.30, 0.50, 0.70, 0.85, 0.95],
) -> dict:
    """Monte-Carlo exact empirical latency quantiles for Track C (Gate + conditional Track B)
    across realistic enterprise clean-traffic fractions f."""
    gate_p50 = float(track_c_routing["gate_latency_ms"]["p50_ms"])
    gate_p95 = float(track_c_routing["gate_latency_ms"]["p95_ms"])
    gate_mean = float(track_c_routing["gate_latency_ms"]["mean_ms"])
    slm_dirty = np.array(track_b_lat["batch1_latency_ms"]["raw_dirty_ms"], dtype=np.float64)
    slm_all = np.array(track_b_lat["batch1_latency_ms"]["raw_all_ms"], dtype=np.float64)

    r_clean = float(track_c_routing["routing_stats"]["clean_ame_fpr_test"]["routed_rate"])
    r_dirty = float(track_c_routing["routing_stats"]["conll2014_test"]["routed_rate"])

    rng = np.random.default_rng(42)
    n_sim = 20000
    by_f = {}
    for f in clean_fractions:
        is_clean = rng.random(n_sim) < f
        routed = np.where(is_clean, rng.random(n_sim) < r_clean, rng.random(n_sim) < r_dirty)
        slm_draws = rng.choice(slm_dirty if len(slm_dirty) else slm_all, size=n_sim, replace=True)
        total_lat = gate_mean + np.where(routed, slm_draws, 0.0)
        by_f[f"{int(f*100)}pct_clean"] = {
            "clean_share": f,
            "slm_invoked_rate": round(float(routed.mean()), 4),
            "mean_ms": round(float(total_lat.mean()), 2),
            "p50_ms": round(float(np.percentile(total_lat, 50)), 2),
            "p95_ms": round(float(np.percentile(total_lat, 95)), 2),
            "p99_ms": round(float(np.percentile(total_lat, 99)), 2),
        }
    return {
        "gate_p50_ms": gate_p50,
        "gate_p95_ms": gate_p95,
        "clean_routed_rate": r_clean,
        "dirty_routed_rate": r_dirty,
        "stratified_by_clean_share": by_f,
    }


def extract_failure_taxonomy(
    preds_root: pathlib.Path,
    primary_tag: str,
    nli_model_name: str | None = None,
) -> dict:
    """Extract >=25 concrete, diverse categorized failures of the fine-tuned SLM
    across CoNLL-2014, W&I dev, FCE PT-L1, PT-EN calques, and Clean AmE FPR."""
    buckets: dict[str, list[dict]] = {
        "1_clean_false_positive_over_edit": [],
        "2_missed_subtle_pt_en_calque_or_false_friend": [],
        "3_domain_jargon_or_proper_noun_corrupted": [],
        "4_over_edited_or_style_drift_on_gec": [],
        "5_missed_grammar_agreement_or_preposition": [],
    }

    # 1. Clean AmE FPR failures
    clean_rows = load_jsonl(preds_root / primary_tag / "clean_ame_fpr_test.preds.jsonl")
    for r in clean_rows:
        if normalize_strict(r["x"]) != normalize_strict(r["pred"]):
            buckets["1_clean_false_positive_over_edit"].append(
                {
                    "suite": "clean_ame_fpr_test",
                    "source": r.get("source", ""),
                    "register": r.get("register", ""),
                    "x": r["x"],
                    "gold": r["x"],
                    "pred": r["pred"],
                    "why": "Modified a clean native American English sentence (false positive).",
                }
            )

    # 2. Missed PT-EN calques / false friends
    calque_rows = load_jsonl(preds_root / primary_tag / "pt_en_calque_test.preds.jsonl")
    for r in calque_rows:
        if normalize_strict(r["pred"]) != normalize_strict(r["y_gold"]):
            if normalize_strict(r["pred"]) == normalize_strict(r["x"]):
                buckets["2_missed_subtle_pt_en_calque_or_false_friend"].append(
                    {
                        "suite": "pt_en_calque_test",
                        "category": r.get("category", ""),
                        "x": r["x"],
                        "gold": r["y_gold"],
                        "pred": r["pred"],
                        "why": f"Copied verbatim (missed {r.get('category','calque')} error).",
                    }
                )
            else:
                buckets["4_over_edited_or_style_drift_on_gec"].append(
                    {
                        "suite": "pt_en_calque_test",
                        "category": r.get("category", ""),
                        "x": r["x"],
                        "gold": r["y_gold"],
                        "pred": r["pred"],
                        "why": f"Edited differently from minimal gold fix on {r.get('category','calque')}.",
                    }
                )

    # 3 & 4 & 5. CoNLL-2014, W&I dev, and FCE PT-L1 errors
    import re
    jargon_pat = re.compile(r"\b([A-Z]{2,}|[A-Z][a-z]+[A-Z][a-z]+|\d+(?:\.\d+)?%?|https?://|API|SQL|DNS|GPU|COVID|RNA|DNA|HTTP|AWS|CLI|SDK|OAuth|Kafka|Docker)\b")
    for suite in ["conll2014_test", "fce_pt_test", "wi_dev"]:
        rows = load_jsonl(preds_root / primary_tag / f"{suite}.preds.jsonl")
        for r in rows:
            x, g, p = normalize_strict(r["x"]), normalize_strict(r["y_gold"]), normalize_strict(r["pred"])
            if p == g:
                continue
            # Check jargon/proper-noun corruption: capitalized or tech token present in x & g but lost in p
            x_jarg = set(jargon_pat.findall(x))
            g_jarg = set(jargon_pat.findall(g))
            p_jarg = set(jargon_pat.findall(p))
            lost_jarg = (x_jarg & g_jarg) - p_jarg
            if lost_jarg and len(buckets["3_domain_jargon_or_proper_noun_corrupted"]) < 25:
                buckets["3_domain_jargon_or_proper_noun_corrupted"].append(
                    {
                        "suite": suite,
                        "x": x,
                        "gold": g,
                        "pred": p,
                        "why": f"Altered or dropped acronym/jargon token(s): {sorted(lost_jarg)[:3]}",
                    }
                )
            elif x != g and p == x and len(buckets["5_missed_grammar_agreement_or_preposition"]) < 25:
                buckets["5_missed_grammar_agreement_or_preposition"].append(
                    {
                        "suite": suite,
                        "x": x,
                        "gold": g,
                        "pred": p,
                        "why": "Under-corrected: left genuine grammatical error untouched.",
                    }
                )
            elif abs(len(p.split()) - len(x.split())) >= 4 and len(buckets["4_over_edited_or_style_drift_on_gec"]) < 25:
                buckets["4_over_edited_or_style_drift_on_gec"].append(
                    {
                        "suite": suite,
                        "x": x,
                        "gold": g,
                        "pred": p,
                        "why": f"Excessive rewrite length delta ({len(p.split()) - len(x.split()):+d} words vs source).",
                    }
                )

    # Curate top 6 per category -> 30 concrete failures total
    curated = {k: v[:6] for k, v in buckets.items()}
    return {
        "primary_tag": primary_tag,
        "bucket_totals_found": {k: len(v) for k, v in buckets.items()},
        "curated_examples": curated,
    }


def make_plots(summary: dict, fig_dir: pathlib.Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    tags = list(summary["models"].keys())
    labels = [summary["models"][t]["display_name"] for t in tags]

    style_map = {
        "zero_shot_4b":              ("#d62728", "X", 115),
        "zero_shot_14b_fp8":         ("#e377c2", "D", 105),
        "zero_shot_30b_a3b":         ("#ff7f0e", "P", 115),
        "track_a_sft_4b":            ("#1f77b4", "o", 120),
        "track_b_dpo_4b":            ("#8c564b", "v", 120),
        "track_b2_onpolicy_dpo_4b":  ("#2ca02c", "*", 230),
        "track_c_gated_b1_4b":       ("#7f7f7f", "^", 115),
        "track_c_gated_4b":          ("#9467bd", "s", 115),
        "track_c_gated_b2_fast_4b":  ("#008080", "h", 130),
        "zero_shot_230m":            ("#bcbd22", "X", 115),
        "track_a_sft_230m":          ("#17becf", "o", 120),
        "track_b2_onpolicy_dpo_230m":("#00a676", "*", 230),
    }
    short_lbl = {
        "zero_shot_4b":              "Zero-Shot 4B",
        "zero_shot_14b_fp8":         "Zero-Shot 14B-FP8",
        "zero_shot_30b_a3b":         "Zero-Shot 30B-A3B",
        "track_a_sft_4b":            "Track A (4B SFT)",
        "track_b_dpo_4b":            "Track B1 (4B Off-DPO)",
        "track_b2_onpolicy_dpo_4b":  "Track B2 (4B On-DPO)",
        "track_c_gated_b1_4b":       "Track C: Gate(0.56)+B1",
        "track_c_gated_4b":          "Track C: Gate(0.21)+B2",
        "track_c_gated_b2_fast_4b":  "Track C: Gate(0.50)+B2",
        "zero_shot_230m":            "Zero-Shot LFM2.5-230M",
        "track_a_sft_230m":          "Track A (230M SFT)",
        "track_b2_onpolicy_dpo_230m":"Track B2 (230M On-DPO)",
    }
    fallback_colors = ["#d62728", "#e377c2", "#ff7f0e", "#1f77b4", "#8c564b", "#2ca02c", "#7f7f7f", "#9467bd", "#008080"]
    fallback_markers = ["X", "D", "P", "o", "v", "*", "^", "s", "h"]

    def get_style(i: int, t: str):
        return style_map.get(t, (fallback_colors[i % len(fallback_colors)], fallback_markers[i % len(fallback_markers)], 115))

    # Plot 1: 2x2 Pareto Frontier — Full view (top) + Zoomed <10% FPR view with 95% CIs (bottom)
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6), dpi=170)
    benches_p1 = [
        ("conll2014_ame", "CoNLL-2014 Test (AmE-compat)"),
        ("wi_dev_ame", "W&I+LOCNESS Dev (AmE-compat)"),
    ]

    for col_idx, (bench_key, btitle) in enumerate(benches_p1):
        ax_full = axes[0, col_idx]
        ax_zoom = axes[1, col_idx]

        # Shaded <5% FPR target zone on both panels
        ax_full.axvspan(-2.0, 5.0, color="#d9f2d9", alpha=0.45, zorder=1)
        ax_zoom.axvspan(0.0, 5.0, color="#d9f2d9", alpha=0.45, zorder=1)
        ax_full.axvline(5.0, color="#1a7f37", linestyle="--", linewidth=1.3, alpha=0.9, zorder=2, label="Target Clean FPR < 5%")
        ax_zoom.axvline(5.0, color="#1a7f37", linestyle="--", linewidth=1.4, alpha=0.9, zorder=2)

        zoom_pts = []
        for i, t in enumerate(tags):
            m = summary["models"][t]
            fpr = m["clean_ame_fpr"]["strict_fpr"] * 100.0
            fpr_ci = [c * 100.0 for c in m["clean_ame_fpr"]["strict_ci95"]]
            f05 = m["errant"][bench_key]["f05"] * 100.0
            f05_ci = m["errant"][bench_key].get("ci95")
            col, mk, ms = get_style(i, t)
            lbl = labels[i]

            ax_full.scatter(fpr, f05, s=ms, color=col, marker=mk, zorder=5, edgecolors="black", linewidths=0.8, label=lbl)
            if fpr >= 20.0:
                ax_full.annotate(
                    short_lbl.get(t, lbl), (fpr, f05),
                    textcoords="offset points", xytext=(-9, 2 if t != "zero_shot_4b" else -3),
                    ha="right", va="center", fontsize=8.5,
                )
            else:
                zoom_pts.append((i, t, fpr, fpr_ci, f05, f05_ci, col, mk, ms))

        # Highlight zoom box on top panel
        z_ys = [p[4] for p in zoom_pts]
        if z_ys:
            y_lo_box, y_hi_box = min(z_ys) - 1.5, max(z_ys) + 1.8
            rect = plt.Rectangle((0.5, y_lo_box), 9.0, y_hi_box - y_lo_box, fill=False, edgecolor="#333333", linestyle=":", linewidth=1.2, zorder=3)
            ax_full.add_patch(rect)
            ax_full.annotate(
                "Fine-tuned & Gated\n(zoomed below)", xy=(9.5, (y_lo_box + y_hi_box) / 2),
                xytext=(17.0, (y_lo_box + y_hi_box) / 2 - 2.5),
                fontsize=8.3, color="#222222", ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
            )

        ax_full.set_title(f"{btitle} — All Models (Full FPR Scale)", fontsize=10.8, fontweight="bold")
        ax_full.set_xlabel("Clean Native AmE False Positive Rate (%) ↓ better", fontsize=9.5)
        ax_full.set_ylabel("ERRANT F0.5 (%) ↑ better", fontsize=9.5)
        ax_full.set_xlim(-2.0, 72.0)
        ax_full.set_ylim(21.0, max(p[4] for p in zoom_pts) + 5.0 if zoom_pts else 64.0)
        ax_full.grid(True, alpha=0.28)

        # Bottom zoomed panel (<10% FPR) with Wilson FPR CIs and cluster-bootstrap F0.5 CIs
        # Compute non-dominated Pareto frontier among fine-tuned points (lower FPR, higher F0.5)
        pareto = []
        for p in sorted(zoom_pts, key=lambda r: (r[2], -r[4])):
            if not pareto or p[4] > pareto[-1][4]:
                pareto.append(p)
        if len(pareto) >= 2:
            ax_zoom.plot(
                [p[2] for p in pareto], [p[4] for p in pareto],
                linestyle="-.", color="#1a7f37", linewidth=1.5, alpha=0.75, zorder=3, label="Empirical Pareto Frontier",
            )

        # Custom clean callout offsets for zoomed panel to guarantee zero text overlap
        if bench_key == "conll2014_ame":
            zoom_offsets = {
                "track_c_gated_b2_fast_4b": (-10, -34, "left"),
                "track_c_gated_4b":         (-16, 36, "center"),
                "track_b2_onpolicy_dpo_4b": (42, 22, "left"),
                "track_c_gated_b1_4b":      (14, -18, "left"),
                "track_a_sft_4b":           (14, 24, "left"),
                "track_b_dpo_4b":           (-4, -30, "center"),
                "track_a_sft_230m":         (16, -12, "left"),
                "track_b2_onpolicy_dpo_230m":(16, 16, "left"),
            }
        else:
            zoom_offsets = {
                "track_c_gated_b2_fast_4b": (-12, -32, "left"),
                "track_c_gated_4b":         (-22, 38, "center"),
                "track_b2_onpolicy_dpo_4b": (28, 34, "left"),
                "track_c_gated_b1_4b":      (22, -22, "left"),
                "track_a_sft_4b":           (22, 16, "left"),
                "track_b_dpo_4b":           (-4, -30, "center"),
                "track_a_sft_230m":         (16, -12, "left"),
                "track_b2_onpolicy_dpo_230m":(16, 16, "left"),
            }

        for i, t, fpr, fpr_ci, f05, f05_ci, col, mk, ms in zoom_pts:
            xerr = [[max(0.0, fpr - fpr_ci[0])], [max(0.0, fpr_ci[1] - fpr)]]
            yerr = [[max(0.0, f05 - f05_ci[0] * 100.0)], [max(0.0, f05_ci[1] * 100.0 - f05)]] if f05_ci else None
            ax_zoom.errorbar(
                fpr, f05, xerr=xerr, yerr=yerr, fmt="none", ecolor=col, elinewidth=1.0, capsize=2.5, alpha=0.45, zorder=4
            )
            ax_zoom.scatter(fpr, f05, s=ms * 1.15, color=col, marker=mk, zorder=6, edgecolors="black", linewidths=0.9)
            dx, dy, ha = zoom_offsets.get(t, (10, 6, "left"))
            ax_zoom.annotate(
                f"{short_lbl.get(t, t)}\n({fpr:.2f}%, {f05:.2f})",
                (fpr, f05), textcoords="offset points", xytext=(dx, dy),
                ha=ha, va="center", fontsize=7.9,
                fontweight="bold" if t in ("track_b2_onpolicy_dpo_4b", "track_b2_onpolicy_dpo_230m") else "normal",
                arrowprops=dict(arrowstyle="-", color="#555555", lw=0.75, alpha=0.85),
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.93),
                zorder=8,
            )

        ax_zoom.set_title(f"{btitle} — Zoomed <10% Clean FPR (with 95% CIs)", fontsize=10.8, fontweight="bold")
        ax_zoom.set_xlabel("Clean Native AmE False Positive Rate (%) ↓ better", fontsize=9.5)
        ax_zoom.set_ylabel("ERRANT F0.5 (%) ↑ better", fontsize=9.5)
        ax_zoom.set_xlim(0.5, 10.6)
        if bench_key == "conll2014_ame":
            ax_zoom.set_ylim(51.5, 62.5)
        else:
            ax_zoom.set_ylim(47.8, 55.3)
        ax_zoom.grid(True, alpha=0.28)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=4, fontsize=8.6, frameon=True, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Pasqualina Minimal-Edit Pareto Frontier: GEC Quality (ERRANT F0.5) vs. Over-Editing (Clean FPR)", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0.06, 1, 0.97])
    plt.savefig(fig_dir / "pareto_f05_vs_fpr.png", bbox_inches="tight")
    plt.close()

    # Plot 2: Multi-benchmark F0.5 grouped bars + PT-EN Calque F0.5 (with value annotations on key models)
    fig, ax = plt.subplots(figsize=(13.0, 5.4), dpi=170)
    benches = ["conll2014_ame", "wi_dev_ame", "fce_pt_ame", "pt_en_calque"]
    bench_labels = ["CoNLL-2014 (AmE)", "W&I+LOCNESS Dev (AmE)", "FCE PT-L1 (AmE)", "PT-EN Calques (18 Cat.)"]
    x = np.arange(len(benches))
    w = 0.84 / max(len(tags), 1)
    for i, t in enumerate(tags):
        col, _, _ = get_style(i, t)
        vals = [summary["models"][t]["errant"][b]["f05"] * 100.0 for b in benches]
        bars = ax.bar(
            x + (i - (len(tags) - 1) / 2) * w, vals, width=w, label=labels[i],
            color=col, edgecolor="black", linewidth=0.55, alpha=0.92,
        )
        if t in (
            "zero_shot_14b_fp8",
            "track_a_sft_4b",
            "track_b2_onpolicy_dpo_4b",
            "track_c_gated_b2_fast_4b",
            "track_a_sft_230m",
            "track_b2_onpolicy_dpo_230m",
        ):
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7.2,
                    fontweight="bold" if t in ("track_b2_onpolicy_dpo_4b", "track_b2_onpolicy_dpo_230m") else "normal",
                    rotation=90,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(bench_labels, fontsize=10.2, fontweight="bold")
    ax.set_ylabel("ERRANT F0.5 (%) ↑ better", fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_title("Minimal-Edit GEC & PT-EN Calque Quality Across All Four Frozen Benchmarks", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.2, ncol=3, loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(fig_dir / "benchmark_f05_comparison.png", bbox_inches="tight")
    plt.close()

    # Plot 3: Track C Stratified P95 & P50 Latency + Effective $/1M Tokens vs Clean Traffic Fraction
    track_c_tags = [t for t in tags if "track_c_stratified_latency" in summary["models"][t]]
    pref_b = "track_b2_onpolicy_dpo_4b" if "track_b2_onpolicy_dpo_4b" in tags else (
        [t for t in tags if "track_b" in t][-1] if any("track_b" in t for t in tags) else None
    )
    if track_c_tags and pref_b:
        tb_p95 = summary["models"][pref_b]["unit_economics"]["batch1_p95_ms"]
        tb_p50 = summary["models"][pref_b]["unit_economics"]["batch1_p50_ms"]
        tb_cost = summary["models"][pref_b]["unit_economics"]["self_hosted_usd_per_1m_batched"]
        tb_disp = summary["models"][pref_b].get("display_name", pref_b)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0), dpi=170)
        c_palette = [("#9467bd", "s", "-"), ("#008080", "h", "-"), ("#7f7f7f", "^", "--")]
        plot_c_tags = [t for t in ["track_c_gated_4b", "track_c_gated_b2_fast_4b"] if t in track_c_tags]
        if not plot_c_tags:
            plot_c_tags = track_c_tags[:2]
        for idx_c, c_tag in enumerate(plot_c_tags):
            tc = summary["models"][c_tag]["track_c_stratified_latency"]["stratified_by_clean_share"]
            c_disp = short_lbl.get(c_tag, summary["models"][c_tag]["display_name"])
            fs = [v["clean_share"] * 100 for v in tc.values()]
            c_p95 = [v["p95_ms"] for v in tc.values()]
            c_p50 = [v["p50_ms"] for v in tc.values()]
            c_inv = [v["slm_invoked_rate"] * 100 for v in tc.values()]
            c_usd = [tb_cost * v["slm_invoked_rate"] + 0.005 for v in tc.values()]
            col, mk, ls = c_palette[idx_c % len(c_palette)]
            ax1.plot(fs, c_p95, marker=mk, linestyle=ls, linewidth=2.3, color=col, label=f"{c_disp} P95")
            ax1.plot(fs, c_p50, marker=mk, linestyle=":", linewidth=2.0, color=col, alpha=0.85, label=f"{c_disp} P50")
            ax2.plot(fs, c_usd, marker=mk, linestyle=ls, linewidth=2.3, color=col, label=f"{c_disp} (batched $/1M)")
            for x_f, y_u, inv in zip(fs, c_usd, c_inv):
                if x_f in (0, 50, 70, 95):
                    ax2.annotate(f"${y_u:.3f}\n({inv:.0f}%)", (x_f, y_u), textcoords="offset points", xytext=(0, 8 if idx_c == 0 else -20), ha="center", fontsize=7.4, color=col)

        ax1.axhline(tb_p95, linestyle="--", color="#2ca02c", linewidth=1.7, label=f"{tb_disp} P95 ({tb_p95:.0f} ms)")
        ax1.axhline(tb_p50, linestyle=":", color="#2ca02c", linewidth=1.7, label=f"{tb_disp} P50 ({tb_p50:.0f} ms)")
        ax1.set_xlabel("Clean Native English Share in Traffic (%)", fontsize=9.8)
        ax1.set_ylabel("End-to-End Batch-1 Latency on L4 (ms)", fontsize=9.8)
        ax1.set_title("Batch-1 P50 & P95 Latency vs. Clean Share", fontsize=10.8, fontweight="bold")
        ax1.set_ylim(0, 1780)
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=7.2, loc="lower left", bbox_to_anchor=(0.01, 0.50), frameon=True, framealpha=0.95)

        ax2.axhline(tb_cost, linestyle="--", color="#2ca02c", linewidth=1.7, label=f"{tb_disp} (${tb_cost:.4f}/1M)")
        ax2.set_xlabel("Clean Native English Share in Traffic (%)", fontsize=9.8)
        ax2.set_ylabel("Effective Batched Cost on L4 ($ / 1M tokens)", fontsize=9.8)
        ax2.set_title("Effective Cost & SLM Invocation Rate vs. Clean Share", fontsize=10.8, fontweight="bold")
        ax2.set_ylim(0.0, 0.068)
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=8.1, loc="upper right", frameon=True)

        fig.suptitle("Track C ModernBERT-base Gating: Latency Collapse & Unit Economics on NVIDIA L4", fontsize=12.0, fontweight="bold")
        fig.text(
            0.5, 0.01,
            "Reference commercial APIs (3.3:1 in:out token ratio): Gemini 4 Carbon USD 7.72/1M std (USD 3.86/1M batch)  |  Claude Sonnet 5.5 / GPT-6.2 Sol USD 3.86/1M  |  Gemini 4 Hydrogen USD 2.90/1M",
            ha="center", va="bottom", fontsize=8.0, color="#444444", style="italic",
        )
        plt.tight_layout(rect=[0, 0.04, 1, 0.95])
        plt.savefig(fig_dir / "track_c_latency_vs_clean_share.png", bbox_inches="tight")
        plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/work/pasquialina-new/data")
    ap.add_argument("--preds_root", default="/work/pasquialina-new/eval_preds")
    ap.add_argument("--out_dir", default="/work/pasquialina-new/reports")
    ap.add_argument("--tags", nargs="+", default=[])
    ap.add_argument("--display_names", nargs="+", default=[])
    ap.add_argument("--primary_slm_tag", default="track_b2_onpolicy_dpo_4b")
    ap.add_argument("--nli_json", default=None, help="Optional path to NLI scores JSON (defaults to preds_root/nli_semantic_scores.json)")
    ap.add_argument("--baseline_metrics_json", default=None, help="Optional existing pareto_metrics.json whose models are merged into the output for side-by-side plots")
    ap.add_argument("--l4_usd_per_hr", type=float, default=0.55)
    ap.add_argument("--errant_bin_dir", default="/work/pasquialina-new/.venv/bin")
    ap.add_argument("--n_bootstrap", type=int, default=1000)
    ap.add_argument("--replot_only", action="store_true", help="Regenerate figures from existing out_dir/pareto_metrics.json")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    if args.replot_only:
        summary = json.loads((out_dir / "pareto_metrics.json").read_text(encoding="utf-8"))
        make_plots(summary, out_dir / "figures")
        print(f"[EvalHarness] Replotted figures to {out_dir / 'figures'}", flush=True)
        return

    assert len(args.tags) > 0 and len(args.tags) == len(args.display_names)
    data_dir = pathlib.Path(args.data_dir)
    preds_root = pathlib.Path(args.preds_root)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    errant_bin = pathlib.Path(args.errant_bin_dir)

    # Load NLI scores if computed on GPU
    nli_path = pathlib.Path(args.nli_json) if args.nli_json else (preds_root / "nli_semantic_scores.json")
    nli_all = json.loads(nli_path.read_text(encoding="utf-8")) if nli_path.exists() else {}

    # Load M2 metadata & build LOCNESS N.dev human-gold 0-edit index mapping into wi_dev
    conll_m2 = data_dir / "raw/conll14st-test-data/noalt/official-2014.combined.m2"
    wi_m2 = data_dir / "raw/wi+locness/m2/ABCN.dev.gold.bea19.m2"
    n_dev_m2 = data_dir / "raw/wi+locness/m2/N.dev.gold.bea19.m2"
    fce_pt_m2 = data_dir / "processed/eval/fce_pt_test.m2"

    # Build index sets for AmE-compatible slices + LOCNESS N.dev human-gold 0-edit
    conll_meta = load_jsonl(data_dir / "processed/eval/conll2014_test.jsonl")
    wi_meta = load_jsonl(data_dir / "processed/eval/wi_dev.jsonl")
    fce_pt_meta = load_jsonl(data_dir / "processed/eval/fce_pt_test.jsonl")
    n_dev_texts = {s.orig_detok.strip() for s in parse_m2_file(n_dev_m2) if s.orig_detok.strip() == s.gold_detok.strip() and not has_bre_marker(s.orig_detok)}

    conll_ame_idx = [i for i, r in enumerate(conll_meta) if not r.get("has_bre_marker", False)]
    wi_ame_idx = [i for i, r in enumerate(wi_meta) if not r.get("has_bre_marker", False)]
    fce_pt_ame_idx = [i for i, r in enumerate(fce_pt_meta) if not r.get("has_bre_marker", False)]
    wi_gold_noop_ame_idx = [i for i, r in enumerate(wi_meta) if not r.get("has_bre_marker", False) and normalize_strict(r["x"]) == normalize_strict(r["y_gold"])]
    wi_locness_noop_ame_idx = [
        i for i, r in enumerate(wi_meta)
        if not r.get("has_bre_marker", False)
        and (r.get("cefr_group") == "N" or r["x"].strip() in n_dev_texts)
        and normalize_strict(r["x"]) == normalize_strict(r["y_gold"])
    ]

    print(
        f"[EvalHarness] Slices: CoNLL AmE={len(conll_ame_idx)}/{len(conll_meta)}, "
        f"W&I AmE={len(wi_ame_idx)}/{len(wi_meta)}, FCE-PT AmE={len(fce_pt_ame_idx)}/{len(fce_pt_meta)}, "
        f"LOCNESS N.dev 0-edit={len(wi_locness_noop_ame_idx)}, W&I all 0-edit={len(wi_gold_noop_ame_idx)}",
        flush=True,
    )

    summary = {"models": {}, "reference_api_economics": {}}
    if args.baseline_metrics_json:
        base_path = pathlib.Path(args.baseline_metrics_json)
        if base_path.exists():
            base_sum = json.loads(base_path.read_text(encoding="utf-8"))
            summary["models"].update(base_sum.get("models", {}))
            print(f"[EvalHarness] Preloaded {len(summary['models'])} baseline models from {base_path}", flush=True)

    # Compute Dec-2026 commercial frontier API $/1M mixed tokens using observed in:out token ratio (~3.3:1 for short GEC prompts)
    for api_name, (p_in, p_out) in {
        "Gemini 4 Carbon (standard)": (4.0, 20.0),
        "Gemini 4 Carbon (batch)": (2.0, 10.0),
        "Claude Sonnet 5.5 / GPT-6.2 Sol": (2.0, 10.0),
        "Gemini 4 Hydrogen": (1.50, 7.50),
    }.items():
        summary["reference_api_economics"][api_name] = {
            "in_per_1m_usd": p_in,
            "out_per_1m_usd": p_out,
            "mixed_per_1m_at_3.3_ratio_usd": round(api_cost_per_1m_mixed_tokens(p_in, p_out, 3.3), 3),
        }

    # Evaluate each model tag
    lat_cache = {}
    for tag, disp in zip(args.tags, args.display_names):
        print(f"\n=== Evaluating {tag} ({disp}) ===", flush=True)
        tdir = preds_root / tag
        conll_p = load_jsonl(tdir / "conll2014_test.preds.jsonl")
        wi_p = load_jsonl(tdir / "wi_dev.preds.jsonl")
        fce_p = load_jsonl(tdir / "fce_pt_test.preds.jsonl")
        calque_p = load_jsonl(tdir / "pt_en_calque_test.preds.jsonl")
        clean_p = load_jsonl(tdir / "clean_ame_fpr_test.preds.jsonl")

        # 1. ERRANT F0.5 (full & AmE-compatible in a single errant_parallel pass)
        c_res = evaluate_errant_m2_with_slices(
            conll_m2, [r["pred"] for r in conll_p],
            {"full": None, "ame": conll_ame_idx}, errant_bin,
            cluster_ids=[r.get("doc_id", str(i)) for i, r in enumerate(conll_p)],
            n_bootstrap=args.n_bootstrap,
        )
        e_conll_full, e_conll_ame = c_res["full"], c_res["ame"]

        w_res = evaluate_errant_m2_with_slices(
            wi_m2, [r["pred"] for r in wi_p],
            {"full": None, "ame": wi_ame_idx}, errant_bin,
            cluster_ids=[r.get("doc_id", str(i)) for i, r in enumerate(wi_p)],
            n_bootstrap=args.n_bootstrap,
        )
        e_wi_full, e_wi_ame = w_res["full"], w_res["ame"]

        f_res = evaluate_errant_m2_with_slices(
            fce_pt_m2, [r["pred"] for r in fce_p],
            {"full": None, "ame": fce_pt_ame_idx}, errant_bin,
            cluster_ids=[r.get("doc_id", str(i)) for i, r in enumerate(fce_p)],
            n_bootstrap=args.n_bootstrap,
        )
        e_fce_full, e_fce_ame = f_res["full"], f_res["ame"]

        e_calque = eval_errant_plain([r["x"] for r in calque_p], [r["y_gold"] for r in calque_p], [r["pred"] for r in calque_p], errant_bin, n_bootstrap=args.n_bootstrap)

        def ser_er(e):
            return {
                "tp": e.tp, "fp": e.fp, "fn": e.fn,
                "precision": round(e.precision, 4), "recall": round(e.recall, 4), "f05": round(e.f05, 4),
                "ci95": [round(e.ci_low, 4), round(e.ci_high, 4)] if e.ci_low is not None else None,
            }

        # 2. Clean FPR (1,200 clean AmE + per-source + human-gold LOCNESS N.dev & W&I dev 0-edit)
        fpr_clean = compute_clean_fpr([r["x"] for r in clean_p], [r["pred"] for r in clean_p])
        fpr_by_source = {}
        for src in sorted(set(r.get("source", "") for r in clean_p)):
            sub = [r for r in clean_p if r.get("source", "") == src]
            fpr_by_source[src] = compute_clean_fpr([r["x"] for r in sub], [r["pred"] for r in sub])
        fpr_locness_gold = compute_clean_fpr([wi_p[i]["x"] for i in wi_locness_noop_ame_idx], [wi_p[i]["pred"] for i in wi_locness_noop_ame_idx])
        fpr_wi_gold = compute_clean_fpr([wi_p[i]["x"] for i in wi_gold_noop_ame_idx], [wi_p[i]["pred"] for i in wi_gold_noop_ame_idx])

        # 3. Edit Minimalism
        min_conll = compute_edit_minimalism([r["x"] for r in conll_p], [r["pred"] for r in conll_p], [r["y_gold"] for r in conll_p])
        min_wi = compute_edit_minimalism([r["x"] for r in wi_p], [r["pred"] for r in wi_p], [r["y_gold"] for r in wi_p])
        min_calque = compute_edit_minimalism([r["x"] for r in calque_p], [r["pred"] for r in calque_p], [r["y_gold"] for r in calque_p])

        # 4. Semantic Preservation (NLI)
        nli_tag = nli_all.get(tag, {})

        # 5. Unit Economics (vLLM batch-1 latency & $/1M tokens)
        lat_file = tdir / "latency_and_throughput.json"
        routing_file = tdir / "track_c_routing.json"
        unit_econ = {}
        tc_strat = None
        if lat_file.exists():
            lat = json.loads(lat_file.read_text(encoding="utf-8"))
            lat_cache[tag] = lat
            b1 = lat["batch1_latency_ms"]
            agg = lat["batched_aggregate"]
            cost_batched = self_hosted_cost_per_1m_tokens(args.l4_usd_per_hr, agg["batched_total_tok_per_sec"], duty_cycle=0.70)
            b1_tps = (b1["mean_in_tokens"] + b1["mean_out_tokens"]) / (b1["mean_ms"] / 1000.0)
            cost_b1 = self_hosted_cost_per_1m_tokens(args.l4_usd_per_hr, b1_tps, duty_cycle=0.70)
            unit_econ = {
                "gpu_assumption": f"NVIDIA L4 @ ${args.l4_usd_per_hr:.2f}/hr, 70% duty cycle",
                "batch1_p50_ms": b1["p50_ms"],
                "batch1_p95_ms": b1["p95_ms"],
                "batch1_mean_ms": b1["mean_ms"],
                "batched_total_tok_per_sec": agg["batched_total_tok_per_sec"],
                "in_to_out_ratio": agg["in_to_out_ratio"],
                "self_hosted_usd_per_1m_batched": round(cost_batched, 4),
                "self_hosted_usd_per_1m_batch1": round(cost_b1, 4),
            }
        elif routing_file.exists():
            rout = json.loads(routing_file.read_text(encoding="utf-8"))
            base_tag = rout["base_track_b"]
            if base_tag in lat_cache:
                tc_strat = compute_track_c_stratified_latency(lat_cache[base_tag], rout)
                base_lat = lat_cache[base_tag]
                base_cost = self_hosted_cost_per_1m_tokens(args.l4_usd_per_hr, base_lat["batched_aggregate"]["batched_total_tok_per_sec"], duty_cycle=0.70)
                s70 = tc_strat["stratified_by_clean_share"]["70pct_clean"]
                s50 = tc_strat["stratified_by_clean_share"]["50pct_clean"]
                unit_econ = {
                    "gpu_assumption": f"ModernBERT gate + Track B on L4 @ ${args.l4_usd_per_hr:.2f}/hr",
                    "gate_only_p50_ms": rout["gate_latency_ms"]["p50_ms"],
                    "gate_only_p95_ms": rout["gate_latency_ms"]["p95_ms"],
                    "batch1_p50_ms_at_50pct_clean": s50["p50_ms"],
                    "batch1_p95_ms_at_50pct_clean": s50["p95_ms"],
                    "batch1_p50_ms_at_70pct_clean": s70["p50_ms"],
                    "batch1_p95_ms_at_70pct_clean": s70["p95_ms"],
                    "slm_invoked_rate_at_70pct_clean": s70["slm_invoked_rate"],
                    "effective_usd_per_1m_at_70pct_clean": round(base_cost * s70["slm_invoked_rate"] + 0.005, 4),
                }

        model_entry = {
            "display_name": disp,
            "errant": {
                "conll2014_full": ser_er(e_conll_full),
                "conll2014_ame": ser_er(e_conll_ame),
                "wi_dev_full": ser_er(e_wi_full),
                "wi_dev_ame": ser_er(e_wi_ame),
                "fce_pt_full": ser_er(e_fce_full),
                "fce_pt_ame": ser_er(e_fce_ame),
                "pt_en_calque": e_calque,
            },
            "clean_ame_fpr": fpr_clean,
            "clean_ame_fpr_by_source": fpr_by_source,
            "human_gold_locness_ndev_fpr": fpr_locness_gold,
            "human_gold_wi_dev_0edit_fpr": fpr_wi_gold,
            "edit_minimalism": {
                "conll2014": min_conll,
                "wi_dev": min_wi,
                "pt_en_calque": min_calque,
            },
            "nli_semantic_preservation": nli_tag,
            "unit_economics": unit_econ,
        }
        if tc_strat is not None:
            model_entry["track_c_stratified_latency"] = tc_strat
        summary["models"][tag] = model_entry

        print(
            f"  CoNLL-14(AmE) F0.5={e_conll_ame.f05*100:.2f} (P={e_conll_ame.precision*100:.1f}/R={e_conll_ame.recall*100:.1f}) | "
            f"W&I(AmE) F0.5={e_wi_ame.f05*100:.2f} | FCE-PT(AmE) F0.5={e_fce_ame.f05*100:.2f} | "
            f"Calque F0.5={e_calque['f05']*100:.2f} | CleanFPR={fpr_clean['strict_fpr']*100:.2f}% | "
            f"LOCNESS-0ed-FPR={fpr_locness_gold['strict_fpr']*100:.2f}%",
            flush=True,
        )

    # Extract 30-example Failure Mode Taxonomy for primary fine-tuned SLM
    if args.primary_slm_tag in summary["models"]:
        failures = extract_failure_taxonomy(preds_root, args.primary_slm_tag)
        (out_dir / "failure_taxonomy.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
        print(f"\n[FailureTaxonomy] Extracted totals for {args.primary_slm_tag}: {failures['bucket_totals_found']}", flush=True)

    (out_dir / "pareto_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_plots(summary, out_dir / "figures")
    print(f"\n[EvalHarness] Saved pareto_metrics.json, failure_taxonomy.json, and plots to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
