#!/usr/bin/env python3
"""Colab GPU script: Track A SFT Baseline (LoRA or Full Fine-Tuning, TRL 1.16+/1.20+).

Trains either LoRA (configurable targets, default Qwen attention+MLP; use
`all-linear` for LFM2.5) or full fine-tuning (`--full_ft`, recommended for
small models like LiquidAI/LFM2.5-230M) on (x -> y_chosen) pairs with
completion-only loss. Saves the trained checkpoint (and merged bf16/fp16 model
when `--merged_dir` is set) for Track B / vLLM evaluation.
"""

import argparse
import inspect
import json
import math
import pathlib
import random
import time

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


class LengthBucketSampler(torch.utils.data.Sampler):
    """Microbatch length-bucketed sampler (zero cross-example attention leak, hits max-len at step 1)."""

    def __init__(self, lengths: list[int], batch_size: int, mega_mult: int = 64, seed: int = 42):
        self.lengths = lengths
        self.batch_size = batch_size
        self.mega_size = batch_size * mega_mult
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        idx = list(range(len(self.lengths)))
        rng.shuffle(idx)
        batches = []
        for i in range(0, len(idx), self.mega_size):
            chunk = idx[i : i + self.mega_size]
            chunk.sort(key=lambda j: self.lengths[j], reverse=True)
            for b in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b : b + self.batch_size])
        if self.epoch == 1 and batches:
            max_b = max(range(len(batches)), key=lambda bi: max(self.lengths[j] for j in batches[bi]))
            first = batches.pop(max_b)
            rng.shuffle(batches)
            batches.insert(0, first)
        else:
            rng.shuffle(batches)
        for batch in batches:
            yield from batch

    def __len__(self):
        return len(self.lengths)


class LengthGroupedSFTTrainer(SFTTrainer):
    def _get_train_sampler(self, train_dataset=None):
        ds = train_dataset if train_dataset is not None else self.train_dataset
        if ds is not None and "input_ids" in ds.column_names:
            lengths = [len(x) for x in ds["input_ids"]]
            return LengthBucketSampler(lengths, batch_size=self.args.per_device_train_batch_size, seed=self.args.seed)
        return super()._get_train_sampler(train_dataset)

SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)


def load_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _dtype_kwarg(dtype: torch.dtype) -> dict:
    """Use `dtype` on transformers>=5 and `torch_dtype` on transformers 4.x."""
    params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    if "dtype" in params:
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def parse_lora_targets(spec: str):
    spec = spec.strip()
    if spec == "all-linear":
        return "all-linear"
    return [m.strip() for m in spec.split(",") if m.strip()]


def resolve_eos_token(tokenizer, override: str | None) -> str:
    if override:
        tok_id = tokenizer.convert_tokens_to_ids(override)
        if tok_id is None or tok_id == tokenizer.unk_token_id:
            raise ValueError(f"EOS override token {override!r} not found in tokenizer vocab")
        return override
    return tokenizer.eos_token or ""


def format_prompt_completion(rows: list[dict], tokenizer, eos_token: str) -> Dataset:
    prompts = []
    completions = []
    for r in rows:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": r["x"]},
        ]
        try:
            p = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            p = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        prompts.append(p)
        completions.append(r["y_chosen"] + eos_token)
    return Dataset.from_dict({"prompt": prompts, "completion": completions})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--val_jsonl", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--merged_dir", default=None)
    ap.add_argument("--full_ft", action="store_true", default=False, help="Train all parameters instead of LoRA")
    ap.add_argument(
        "--lora_targets",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated module names or 'all-linear' (use 'all-linear' for LFM2.5)",
    )
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--eos_token_override", default=None, help="Optional explicit EOS/stop token string (e.g. <|im_end|>)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--per_device_batch", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--max_length", type=int, default=320)
    ap.add_argument("--grad_ckpt", action="store_true", default=False)
    ap.add_argument("--fp16", action="store_true", default=False, help="Use fp16 instead of bf16 (e.g. Colab T4)")
    ap.add_argument("--optim", default="adamw_torch_fused")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_train_samples", type=int, default=0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dtype = torch.float16 if args.fp16 else torch.bfloat16

    train_rows = load_jsonl(pathlib.Path(args.train_jsonl))
    val_rows = load_jsonl(pathlib.Path(args.val_jsonl))
    if args.max_train_samples > 0:
        train_rows = train_rows[: args.max_train_samples]

    print(
        f"[Track A SFT] Base={args.base_model} | mode={'full_ft' if args.full_ft else 'lora'} "
        f"| dtype={'fp16' if args.fp16 else 'bf16'} | train={len(train_rows):,} "
        f"(clean={sum(r.get('is_clean', r['x']==r['y_chosen']) for r in train_rows):,}) | val={len(val_rows):,}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    eos_token = resolve_eos_token(tokenizer, args.eos_token_override)
    print(
        f"[Track A SFT] Tokens: bos={tokenizer.bos_token!r}({tokenizer.bos_token_id}) "
        f"eos={tokenizer.eos_token!r}({tokenizer.eos_token_id}) "
        f"pad={tokenizer.pad_token!r}({tokenizer.pad_token_id}) "
        f"completion_eos={eos_token!r}({tokenizer.convert_tokens_to_ids(eos_token) if eos_token else None})",
        flush=True,
    )

    train_ds = format_prompt_completion(train_rows, tokenizer, eos_token)
    val_ds = format_prompt_completion(val_rows[:1000], tokenizer, eos_token)

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map="auto",
        trust_remote_code=True,
        **_dtype_kwarg(model_dtype),
    )
    model.config.use_cache = False

    peft_config = None
    if not args.full_ft:
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=parse_lora_targets(args.lora_targets),
            bias="none",
            task_type="CAUSAL_LM",
        )

    eff_bs = args.per_device_batch * args.grad_accum
    total_steps = max(1, math.ceil(len(train_ds) / eff_bs * args.epochs))
    warmup_steps = max(10, int(0.03 * total_steps))
    eval_steps = max(50, total_steps // 6)

    sft_config = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_batch,
        per_device_eval_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=not args.fp16,
        fp16=args.fp16,
        optim=args.optim,
        gradient_checkpointing=args.grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.grad_ckpt else None,
        max_length=args.max_length,
        packing=False,
        completion_only_loss=True,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=25,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=2,
    )

    trainer = LengthGroupedSFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    train_res = trainer.train()
    eval_res = trainer.evaluate()

    save_dir = out_dir / ("model" if args.full_ft else "adapter")
    trainer.save_model(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))

    elapsed = time.perf_counter() - t0
    summary = {
        "track": "track_a_sft",
        "base_model": args.base_model,
        "mode": "full_ft" if args.full_ft else "lora",
        "dtype": "fp16" if args.fp16 else "bf16",
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "lora_r": None if args.full_ft else args.lora_r,
        "lora_alpha": None if args.full_ft else args.lora_alpha,
        "lora_targets": None if args.full_ft else args.lora_targets,
        "completion_eos": eos_token,
        "lr": args.lr,
        "epochs": args.epochs,
        "effective_batch_size": eff_bs,
        "total_steps": total_steps,
        "train_loss": round(float(train_res.training_loss), 5),
        "eval_loss": round(float(eval_res["eval_loss"]), 5),
        "elapsed_sec": round(elapsed, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "log_history": trainer.state.log_history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[Track A SFT] Done in {elapsed:.1f}s | train_loss={summary['train_loss']} "
        f"| eval_loss={summary['eval_loss']} | peak_vram={summary['peak_vram_gb']} GB",
        flush=True,
    )

    if args.merged_dir:
        m_path = pathlib.Path(args.merged_dir)
        m_path.mkdir(parents=True, exist_ok=True)
        if args.full_ft:
            print(f"[Track A SFT] Saving full-FT model to {m_path}...", flush=True)
            trainer.model.save_pretrained(str(m_path), safe_serialization=True)
            tokenizer.save_pretrained(str(m_path))
        else:
            print(f"[Track A SFT] Merging adapter into {m_path}...", flush=True)
            del trainer, model
            torch.cuda.empty_cache()
            base = AutoModelForCausalLM.from_pretrained(
                args.base_model, device_map="cpu", trust_remote_code=True, **_dtype_kwarg(model_dtype)
            )
            merged = PeftModel.from_pretrained(base, str(save_dir)).merge_and_unload()
            merged.save_pretrained(str(m_path), safe_serialization=True)
            tokenizer.save_pretrained(str(m_path))
        print(f"[Track A SFT] Saved runnable model to {m_path}", flush=True)


if __name__ == "__main__":
    main()
