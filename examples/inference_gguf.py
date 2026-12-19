"""Fastest way to run Pasqualina locally using the 146 MB Q4_K_M GGUF export.

Benchmarked on the full 2,702-sentence suite (CoNLL-14 AmE 52.57 F0.5,
PT-EN calques 89.41 F0.5, Clean FPR 4.08%):
  - CPU (`llama-bench`): 207.8 tok/s prompt / 42.5 tok/s decode
  - NVIDIA T4 (`-ngl -1`): 73.0 ms P50 / 141.8 ms P95

Install (CPU):
    pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
        "llama-cpp-python>=0.3.38" huggingface_hub

Run:
    python examples/inference_gguf.py
    python examples/inference_gguf.py "Can you make a question about the deploy?"
    python examples/inference_gguf.py --stats "The deployment completed successfully."
    printf "I depend of the cache.\nAll good.\n" | python examples/inference_gguf.py --stdin
    python examples/inference_gguf.py --interactive
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import unicodedata

import llama_cpp
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

REPO_ID = "marinarosa/pasqualina-b2-230m-GGUF"
QUANT_FILES = {
    "q4_k_m": "pasqualina-b2-230m-q4_k_m.gguf",  # 146.3 MiB (fastest, default)
    "q8_0": "pasqualina-b2-230m-q8_0.gguf",  # 235.2 MiB (lossless 8-bit)
    "f16": "pasqualina-b2-230m-f16.gguf",  # 440.5 MiB (FP16 reference)
}
SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)
DEFAULT_EXAMPLES = [
    "Can you make a question about the deploy?",
    "I depend of the cache for this test.",
    "The deployment completed successfully.",
]


def _default_gpu_layers() -> int:
    supports_gpu = getattr(llama_cpp, "llama_supports_gpu_offload", None)
    return -1 if (callable(supports_gpu) and supports_gpu()) else 0


def load_model(
    quant: str,
    model_path: str | None,
    n_gpu_layers: int,
    n_threads: int,
    n_ctx: int,
) -> Llama:
    path = model_path or hf_hub_download(repo_id=REPO_ID, filename=QUANT_FILES[quant])
    return Llama(
        model_path=path,
        n_ctx=n_ctx,
        n_threads=n_threads,
        n_gpu_layers=n_gpu_layers,
        verbose=False,
    )


def edit_text(
    llm: Llama,
    text: str,
    repeat_penalty: float = 1.0,
    max_tokens: int = 256,
    system_prompt: str = SYSTEM_PROMPT,
) -> tuple[str, float, int, bool]:
    src = unicodedata.normalize("NFC", text).strip()
    if not src:
        return "", 0.0, 0, False
    t0 = time.perf_counter()
    resp = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": src},
        ],
        temperature=0.0,
        repeat_penalty=repeat_penalty,
        max_tokens=max_tokens,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    out = unicodedata.normalize("NFC", resp["choices"][0]["message"]["content"] or "").strip()
    out_toks = int(resp.get("usage", {}).get("completion_tokens", 0))
    return out, dt_ms, out_toks, (out != src)


def _format_stats(dt_ms: float, out_toks: int, changed: bool) -> str:
    tps = (out_toks / (dt_ms / 1000.0)) if dt_ms > 0 and out_toks > 0 else 0.0
    label = "edited" if changed else "verbatim"
    return f"[{label} | {dt_ms:.1f} ms | {out_toks} tok | {tps:.1f} tok/s]"


def parse_args() -> argparse.Namespace:
    default_threads = max(1, min(os.cpu_count() or 2, 4))
    parser = argparse.ArgumentParser(
        description="Run Pasqualina B2 230M with llama.cpp (Q4_K_M GGUF by default)."
    )
    parser.add_argument("texts", nargs="*", help="One or more texts to edit.")
    parser.add_argument(
        "--quant",
        choices=sorted(QUANT_FILES.keys()),
        default="q4_k_m",
        help="GGUF quantization to download from Hugging Face (default: q4_k_m).",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional local path to a .gguf file (skips download).",
    )
    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=None,
        help="Layers to offload to GPU (-1 = all, 0 = CPU only). Auto-detected by default.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=default_threads,
        help=f"CPU threads (default: {default_threads}).",
    )
    parser.add_argument("--n-ctx", type=int, default=1024, help="Context size (default: 1024).")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max output tokens.")
    parser.add_argument(
        "--repeat-penalty",
        type=float,
        default=1.0,
        help="Keep at 1.0! LFM2.5's inherited 1.05 default raises Clean FPR from 4.0%% to 7.0%%.",
    )
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="Read one sentence per line from stdin and write edited lines to stdout.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Keep the model loaded in memory and edit lines interactively.",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print latency, token count, and edit status to stderr.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    n_gpu_layers = _default_gpu_layers() if args.gpu_layers is None else args.gpu_layers
    llm = load_model(
        quant=args.quant,
        model_path=args.model_path,
        n_gpu_layers=n_gpu_layers,
        n_threads=args.threads,
        n_ctx=args.n_ctx,
    )

    def run_one(text: str, show_input: bool) -> None:
        out, dt_ms, out_toks, changed = edit_text(
            llm,
            text,
            repeat_penalty=args.repeat_penalty,
            max_tokens=args.max_tokens,
        )
        if show_input:
            print(f"Input:  {text}")
            print(f"Output: {out}")
        else:
            print(out, flush=True)
        if args.stats:
            print(_format_stats(dt_ms, out_toks, changed), file=sys.stderr, flush=True)

    if args.interactive:
        print("Pasqualina ready (Ctrl-D to exit).", file=sys.stderr)
        for line in sys.stdin:
            text = line.strip()
            if not text:
                continue
            run_one(text, show_input=False)
        return

    if args.stdin:
        for line in sys.stdin:
            text = line.rstrip("\r\n")
            if not text.strip():
                print("", flush=True)
                continue
            run_one(text, show_input=False)
        return

    if args.texts:
        show_input = len(args.texts) > 1
        for text in args.texts:
            run_one(text, show_input=show_input)
        return

    for text in DEFAULT_EXAMPLES:
        run_one(text, show_input=True)


if __name__ == "__main__":
    main()
