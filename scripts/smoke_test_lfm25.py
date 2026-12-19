#!/usr/bin/env python3
"""Colab pre-flight smoke test for LiquidAI/LFM2.5-230M.

Verifies before spending training compute:
  1. transformers version and model_type / architecture / parameter count
  2. Exact leaf Linear/Conv module names (for verifying LoRA targets if used)
  3. Tokenizer bos / eos / pad / <|im_end|> IDs and rendered chat template
  4. Finite forward pass under BOTH right-padding (SFT) and left-padding (DPO)
     to catch any Lfm2ShortConv padding-mask issue early
  5. Deterministic greedy generation on 2 Pasqualina test sentences
  6. Optional vLLM load + generation check (--check_vllm)
"""

import argparse
import inspect
import json
import pathlib
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)

TEST_SENTENCES = [
    "Can you make a question about the deploy?",
    "The deployment completed successfully.",
]


def _dtype_kwarg(dtype: torch.dtype) -> dict:
    params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    if "dtype" in params:
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def test_padded_forward(model, tokenizer, padding_side: str) -> dict:
    old_side = tokenizer.padding_side
    tokenizer.padding_side = padding_side
    try:
        batch_texts = [
            "Short sentence.",
            "This is a significantly longer sentence meant to trigger padding mask propagation through conv and attention blocks.",
        ]
        enc = tokenizer(batch_texts, padding=True, return_tensors="pt").to(model.device)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        with torch.inference_mode():
            out = model(**enc, labels=labels)
        loss_val = float(out.loss.detach().float().item())
        logits_finite = bool(torch.isfinite(out.logits).all().item())
        return {
            "padding_side": padding_side,
            "seq_len": int(enc["input_ids"].shape[1]),
            "loss": round(loss_val, 5),
            "loss_finite": bool(torch.isfinite(out.loss).item()),
            "logits_finite": logits_finite,
        }
    finally:
        tokenizer.padding_side = old_side


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="LiquidAI/LFM2.5-230M")
    ap.add_argument("--fp16", action="store_true", default=False)
    ap.add_argument("--check_vllm", action="store_true", default=False)
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (torch.float16 if args.fp16 else torch.bfloat16) if device == "cuda" else torch.float32

    print(f"[SmokeTest] transformers={transformers.__version__} torch={torch.__version__} device={device} dtype={dtype}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
    pad_tok_id = tok.convert_tokens_to_ids("<|pad|>")

    sample_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": TEST_SENTENCES[0]},
    ]
    rendered = tok.apply_chat_template(sample_msgs, tokenize=False, add_generation_prompt=True)

    print(f"[SmokeTest] bos={tok.bos_token!r}({tok.bos_token_id}) eos={tok.eos_token!r}({tok.eos_token_id}) pad={tok.pad_token!r}({tok.pad_token_id})", flush=True)
    print(f"[SmokeTest] special ids: <|im_start|>={im_start_id} <|im_end|>={im_end_id} <|pad|>={pad_tok_id}", flush=True)
    print(f"[SmokeTest] rendered chat prompt:\n{rendered!r}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto" if device == "cuda" else "cpu",
        trust_remote_code=True,
        **_dtype_kwarg(dtype),
    ).eval()

    n_params = sum(p.numel() for p in model.parameters())
    leaf_linear_names = sorted(
        {name.split(".")[-1] for name, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)}
    )
    leaf_conv_names = sorted(
        {name.split(".")[-1] for name, mod in model.named_modules() if isinstance(mod, (torch.nn.Conv1d, torch.nn.Conv2d))}
    )
    print(f"[SmokeTest] model_type={model.config.model_type} arch={model.config.architectures} params={n_params:,}", flush=True)
    print(f"[SmokeTest] linear leaf modules: {leaf_linear_names}", flush=True)
    print(f"[SmokeTest] conv leaf modules:   {leaf_conv_names}", flush=True)

    fwd_right = test_padded_forward(model, tok, "right")
    fwd_left = test_padded_forward(model, tok, "left")
    print(f"[SmokeTest] right-pad forward: {fwd_right}", flush=True)
    print(f"[SmokeTest] left-pad forward:  {fwd_left}", flush=True)

    hf_gens = []
    for sent in TEST_SENTENCES:
        p = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": sent}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inp = tok(p, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=96, do_sample=False)
        gen = tok.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        hf_gens.append({"input": sent, "output": gen})
        print(f"[SmokeTest][HF] {sent!r} -> {gen!r}", flush=True)

    report = {
        "model": args.model,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "model_type": model.config.model_type,
        "architectures": model.config.architectures,
        "params": n_params,
        "linear_leaf_modules": leaf_linear_names,
        "conv_leaf_modules": leaf_conv_names,
        "tokens": {
            "bos": [tok.bos_token, tok.bos_token_id],
            "eos": [tok.eos_token, tok.eos_token_id],
            "pad": [tok.pad_token, tok.pad_token_id],
            "im_start_id": im_start_id,
            "im_end_id": im_end_id,
            "pad_tok_id": pad_tok_id,
        },
        "rendered_prompt": rendered,
        "forward_right_pad": fwd_right,
        "forward_left_pad": fwd_left,
        "hf_generations": hf_gens,
    }

    if args.check_vllm:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            import vllm
            from vllm import LLM, SamplingParams

            print(f"[SmokeTest] Checking vLLM {vllm.__version__}...", flush=True)
            llm = LLM(model=args.model, max_model_len=1536, gpu_memory_utilization=0.50, trust_remote_code=True)
            vtok = llm.get_tokenizer()
            prompts = [
                vtok.apply_chat_template(
                    [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": s}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for s in TEST_SENTENCES
            ]
            sp = SamplingParams(temperature=0.0, max_tokens=96)
            outs = llm.generate(prompts, sp)
            v_gens = [{"input": s, "output": o.outputs[0].text.strip()} for s, o in zip(TEST_SENTENCES, outs)]
            for g in v_gens:
                print(f"[SmokeTest][vLLM] {g['input']!r} -> {g['output']!r}", flush=True)
            report["vllm"] = {"ok": True, "version": vllm.__version__, "generations": v_gens}
        except Exception as exc:
            print(f"[SmokeTest][vLLM] FAILED: {type(exc).__name__}: {exc}", flush=True)
            report["vllm"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    if args.out_json:
        out_p = pathlib.Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    ok = fwd_right["loss_finite"] and fwd_right["logits_finite"] and fwd_left["loss_finite"] and fwd_left["logits_finite"]
    if not ok:
        print("[SmokeTest] ERROR: non-finite loss or logits detected!", file=sys.stderr, flush=True)
        sys.exit(1)
    if args.check_vllm and not report["vllm"]["ok"]:
        sys.exit(2)
    print("[SmokeTest] PASS", flush=True)


if __name__ == "__main__":
    main()
