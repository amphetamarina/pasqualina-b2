#!/usr/bin/env python3
"""Colab GPU script: Run full Phase 3 eval inference + pinned vLLM batch-1 latency benchmark.

Runs ONE model per invocation (clean VRAM isolation) using vLLM offline engine:
  1. Generates deterministic (temperature=0.0) predictions on ALL frozen eval suites:
       - conll2014_test.jsonl (1,312 sents)
       - wi_dev.jsonl (4,384 sents)
       - fce_pt_test.jsonl (358 sents)
       - pt_en_calque_test.jsonl (190 sents)
       - clean_ame_fpr_test.jsonl (1,200 sents)
       - optionally clean_ame_cal.jsonl (2,000 sents, for Track B conformal calibration)
  2. Runs pinned batch-1 online-style latency benchmark:
       - 20 warmup requests + 500 stratified requests (250 clean AmE + 250 GEC/calque)
       - Records per-request end-to-end latency (ms), prompt tokens, output tokens,
         P50 / P95 / P99 latency, and sustained batched throughput (total tok/s & out tok/s).
"""

import argparse
import json
import pathlib
import re
import time

import numpy as np
from vllm import LLM, SamplingParams

TRAINED_SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)

ZERO_SHOT_SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. Preserve the original register, formatting, and technical meaning. "
    "If no changes are needed, output the text verbatim. Return ONLY the final text with "
    "no explanation, quotes, or markdown."
)


def load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(p: pathlib.Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def clean_pred(text: str, zero_shot: bool) -> str:
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "assistantfinal" in t:
        t = t.split("assistantfinal")[-1]
    t = t.strip()
    if zero_shot:
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        out = lines[0] if lines else ""
        if len(out) >= 2 and out[0] == '"' and out[-1] == '"' and out.count('"') == 2:
            out = out[1:-1].strip()
        return out
    return t


def fmt_prompts(tokenizer, texts: list[str], system_prompt: str) -> list[str]:
    prompts = []
    for x in texts:
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": x}]
        try:
            p = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            p = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p)
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--zero_shot", action="store_true", default=False)
    ap.add_argument("--include_cal", action="store_true", default=False)
    ap.add_argument("--max_model_len", type=int, default=1536)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    ap.add_argument("--dtype", default="auto", help="vLLM dtype (auto, bfloat16, float16)")
    ap.add_argument("--repetition_penalty", type=float, default=1.0, help="vLLM repetition penalty (e.g. 1.05 for LFM2.5 if looping)")
    ap.add_argument("--stop_tokens", nargs="*", default=None, help="Optional extra stop token strings (e.g. <|im_end|>)")
    ap.add_argument("--n_latency_reqs", type=int, default=500)
    args = ap.parse_args()

    eval_dir = pathlib.Path(args.eval_dir)
    out_dir = pathlib.Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    sys_prompt = ZERO_SHOT_SYSTEM_PROMPT if args.zero_shot else TRAINED_SYSTEM_PROMPT
    print(
        f"[Eval] Loading {args.model} (tag={args.tag}, zero_shot={args.zero_shot}, "
        f"dtype={args.dtype}, rep_pen={args.repetition_penalty}, stop={args.stop_tokens})...",
        flush=True,
    )
    t_load0 = time.perf_counter()
    llm_kwargs = {
        "model": args.model,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "trust_remote_code": True,
    }
    if args.dtype != "auto":
        llm_kwargs["dtype"] = args.dtype
    llm = LLM(**llm_kwargs)
    load_sec = time.perf_counter() - t_load0
    tok = llm.get_tokenizer()
    sp_kwargs = {
        "temperature": 0.0,
        "max_tokens": 256,
        "repetition_penalty": args.repetition_penalty,
    }
    if args.stop_tokens:
        sp_kwargs["stop"] = args.stop_tokens
    sp = SamplingParams(**sp_kwargs)

    suites = [
        "conll2014_test",
        "wi_dev",
        "fce_pt_test",
        "pt_en_calque_test",
        "clean_ame_fpr_test",
    ]
    if args.include_cal:
        suites.append("clean_ame_cal")

    throughput_stats = {}
    all_prompt_toks = 0
    all_out_toks = 0
    all_gen_sec = 0.0

    # Warmup
    _ = llm.generate(fmt_prompts(tok, ["This is a quick warmup sentence."] * 4, sys_prompt), sp)

    for suite in suites:
        rows = load_jsonl(eval_dir / f"{suite}.jsonl")
        prompts = fmt_prompts(tok, [r["x"] for r in rows], sys_prompt)
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp)
        dt = time.perf_counter() - t0
        p_toks = sum(len(o.prompt_token_ids) for o in outs)
        o_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        all_prompt_toks += p_toks
        all_out_toks += o_toks
        all_gen_sec += dt

        pred_rows = []
        for r, o in zip(rows, outs):
            raw = o.outputs[0].text
            pred = clean_pred(raw, zero_shot=args.zero_shot)
            pred_rows.append(
                {
                    **r,
                    "pred": pred,
                    "prompt_tokens": len(o.prompt_token_ids),
                    "output_tokens": len(o.outputs[0].token_ids),
                }
            )
        write_jsonl(out_dir / f"{suite}.preds.jsonl", pred_rows)
        throughput_stats[suite] = {
            "n": len(rows),
            "sec": round(dt, 2),
            "sents_per_sec": round(len(rows) / max(dt, 1e-6), 2),
            "total_tok_per_sec": round((p_toks + o_toks) / max(dt, 1e-6), 1),
            "out_tok_per_sec": round(o_toks / max(dt, 1e-6), 1),
        }
        print(f"  [Suite {suite:20s}] {len(rows):4d} sents in {dt:5.1f}s ({throughput_stats[suite]['sents_per_sec']} sent/s)", flush=True)

    # Pinned Batch-1 Latency Benchmark (20 warmup + 500 stratified requests: 250 clean + 250 dirty)
    clean_rows = load_jsonl(eval_dir / "clean_ame_fpr_test.jsonl")[: args.n_latency_reqs // 2]
    dirty_rows = load_jsonl(eval_dir / "conll2014_test.jsonl")[: args.n_latency_reqs // 2]
    lat_items = [("clean", r["x"]) for r in clean_rows] + [("dirty", r["x"]) for r in dirty_rows]
    lat_prompts = fmt_prompts(tok, [x for _, x in lat_items], sys_prompt)

    print(f"[Eval] Running pinned batch-1 latency benchmark (20 warmup + {len(lat_prompts)} requests)...", flush=True)
    for p in lat_prompts[:20]:
        _ = llm.generate([p], sp, use_tqdm=False)

    clean_lat_ms = []
    dirty_lat_ms = []
    all_lat_ms = []
    b1_in_toks = []
    b1_out_toks = []
    for (kind, _), p in zip(lat_items, lat_prompts):
        t0 = time.perf_counter()
        o = llm.generate([p], sp, use_tqdm=False)[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        all_lat_ms.append(dt_ms)
        if kind == "clean":
            clean_lat_ms.append(dt_ms)
        else:
            dirty_lat_ms.append(dt_ms)
        b1_in_toks.append(len(o.prompt_token_ids))
        b1_out_toks.append(len(o.outputs[0].token_ids))

    arr_all = np.array(all_lat_ms)
    arr_clean = np.array(clean_lat_ms)
    arr_dirty = np.array(dirty_lat_ms)

    latency_report = {
        "model": args.model,
        "tag": args.tag,
        "zero_shot": args.zero_shot,
        "load_sec": round(load_sec, 2),
        "batched_aggregate": {
            "total_prompt_tokens": all_prompt_toks,
            "total_output_tokens": all_out_toks,
            "in_to_out_ratio": round(all_prompt_toks / max(all_out_toks, 1), 3),
            "batched_total_tok_per_sec": round((all_prompt_toks + all_out_toks) / max(all_gen_sec, 1e-6), 1),
            "batched_out_tok_per_sec": round(all_out_toks / max(all_gen_sec, 1e-6), 1),
        },
        "suites": throughput_stats,
        "batch1_latency_ms": {
            "n": len(all_lat_ms),
            "mean_ms": round(float(arr_all.mean()), 2),
            "p50_ms": round(float(np.percentile(arr_all, 50)), 2),
            "p90_ms": round(float(np.percentile(arr_all, 90)), 2),
            "p95_ms": round(float(np.percentile(arr_all, 95)), 2),
            "p99_ms": round(float(np.percentile(arr_all, 99)), 2),
            "clean_p50_ms": round(float(np.percentile(arr_clean, 50)), 2),
            "clean_p95_ms": round(float(np.percentile(arr_clean, 95)), 2),
            "dirty_p50_ms": round(float(np.percentile(arr_dirty, 50)), 2),
            "dirty_p95_ms": round(float(np.percentile(arr_dirty, 95)), 2),
            "mean_in_tokens": round(float(np.mean(b1_in_toks)), 2),
            "mean_out_tokens": round(float(np.mean(b1_out_toks)), 2),
            "raw_all_ms": [round(float(x), 2) for x in all_lat_ms],
            "raw_dirty_ms": [round(float(x), 2) for x in dirty_lat_ms],
        },
    }
    (out_dir / "latency_and_throughput.json").write_text(json.dumps(latency_report, indent=2), encoding="utf-8")
    summary_short = {k: v for k, v in latency_report["batch1_latency_ms"].items() if not k.startswith("raw_")}
    print(f"[Eval {args.tag}] Batch-1 latency:", json.dumps(summary_short, indent=2), flush=True)
    print(f"[Eval {args.tag}] Batched aggregate:", json.dumps(latency_report["batched_aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
