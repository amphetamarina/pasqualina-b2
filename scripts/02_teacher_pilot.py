#!/usr/bin/env python3
"""Colab H100 script: 200-example teacher & zero-shot baseline pilot.

Runs one model per invocation (clean VRAM isolation) using vLLM offline batched
generation on pilot_200.jsonl (100 GEC val + 36 PT-EN calque seeds + 64 Clean AmE).
"""

import argparse
import json
import pathlib
import re
import time

from vllm import LLM, SamplingParams

ZERO_SHOT_SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. Preserve the original register, formatting, and technical meaning. "
    "If no changes are needed, output the text verbatim. Return ONLY the final text with "
    "no explanation, quotes, or markdown."
)


def strip_thinking_and_clean(text: str) -> str:
    # Remove any <think>...</think> or analysis channel tags if a thinking model emits them
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "assistantfinal" in t:
        t = t.split("assistantfinal")[-1]
    t = t.strip()
    # Take first non-empty line if extra commentary leaked after newline, unless multi-line input
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if not lines:
        return ""
    out = lines[0]
    # Strip wrapping quotes only if model wrapped entire output in quotes
    if len(out) >= 2 and out[0] == '"' and out[-1] == '"' and out.count('"') == 2:
        out = out[1:-1].strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pilot_jsonl", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--max_model_len", type=int, default=2048)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.88)
    ap.add_argument("--enable_thinking", action="store_true", default=False)
    ap.add_argument("--reasoning_effort", default=None)
    args = ap.parse_args()

    rows = [json.loads(l) for l in pathlib.Path(args.pilot_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[Pilot] Loading {args.model} on H100 for {len(rows)} examples...", flush=True)
    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
    )
    load_sec = time.perf_counter() - t0
    tokenizer = llm.get_tokenizer()

    prompts = []
    for r in rows:
        msgs = [
            {"role": "system", "content": ZERO_SHOT_SYSTEM_PROMPT},
            {"role": "user", "content": r["x"]},
        ]
        kw = {"tokenize": False, "add_generation_prompt": True}
        try:
            if args.reasoning_effort is not None:
                p = tokenizer.apply_chat_template(msgs, reasoning_effort=args.reasoning_effort, **kw)
            else:
                p = tokenizer.apply_chat_template(msgs, enable_thinking=args.enable_thinking, **kw)
        except TypeError:
            p = tokenizer.apply_chat_template(msgs, **kw)
        prompts.append(p)

    sp = SamplingParams(temperature=0.0, max_tokens=256)
    # Warmup
    _ = llm.generate(prompts[:4], sp)

    t1 = time.perf_counter()
    outputs = llm.generate(prompts, sp)
    gen_sec = time.perf_counter() - t1

    total_in_tok = sum(len(o.prompt_token_ids) for o in outputs)
    total_out_tok = sum(len(o.outputs[0].token_ids) for o in outputs)

    out_path = pathlib.Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_total, clean_mod = 0, 0
    calque_exact, calque_total = 0, 0
    gec_exact, gec_total = 0, 0

    with open(out_path, "w", encoding="utf-8") as f:
        for r, o in zip(rows, outputs):
            raw_pred = o.outputs[0].text
            pred = strip_thinking_and_clean(raw_pred)
            rec = {**r, "pred": pred, "raw_pred": raw_pred}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if r["subset"] == "clean_ame":
                clean_total += 1
                if pred.strip() != r["x"].strip():
                    clean_mod += 1
            elif r["subset"] == "pt_calque_seed":
                calque_total += 1
                if pred.strip() == r["y_gold"].strip():
                    calque_exact += 1
            elif r["subset"] == "gec_val":
                gec_total += 1
                if pred.strip() == r["y_gold"].strip():
                    gec_exact += 1

    summary = {
        "model": args.model,
        "load_sec": round(load_sec, 2),
        "gen_sec": round(gen_sec, 2),
        "out_tok_per_sec": round(total_out_tok / max(gen_sec, 1e-6), 1),
        "total_tok_per_sec": round((total_in_tok + total_out_tok) / max(gen_sec, 1e-6), 1),
        "sents_per_sec": round(len(rows) / max(gen_sec, 1e-6), 1),
        "clean_fpr": round(clean_mod / max(clean_total, 1), 4),
        "clean_mod": f"{clean_mod}/{clean_total}",
        "calque_exact_match": round(calque_exact / max(calque_total, 1), 4),
        "gec_exact_match": round(gec_exact / max(gec_total, 1), 4),
    }
    print("[Pilot Summary]", json.dumps(summary, indent=2), flush=True)
    (out_path.with_suffix(".summary.json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
