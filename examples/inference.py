"""Run Pasqualina on short text examples with deterministic decoding.

Install:
    pip install torch transformers

Run:
    python examples/inference.py
    python examples/inference.py "Can you make a question about the deploy?"
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "marinarosa/pasqualina-b2-230m"  # Reference 4B model: "marinarosa/pasqualina-b2-4b"
SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)


def edit(tokenizer, model, text: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            repetition_penalty=1.0,
            temperature=None,
            top_p=None,
            top_k=None,
        )
    new_tokens = output[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main() -> None:
    texts = sys.argv[1:] or [
        "Can you make a question about the deploy?",
        "The deployment completed successfully.",
    ]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else "cpu",
    )
    for text in texts:
        print(f"Input: {text}")
        print(f"Output: {edit(tokenizer, model, text)}")


if __name__ == "__main__":
    main()
