"""Deterministic inference and synthetic data generation prompts for Pasqualina."""

SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)

# Zero-shot prompt used for open-frontier and base-SLM baselines (same core contract,
# explicit instruction not to add commentary or quotes so output is directly scorable).
ZERO_SHOT_SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. Preserve the original register, formatting, and technical meaning. "
    "If no changes are needed, output the text verbatim. Return ONLY the final text with "
    "no explanation, quotes, or markdown."
)

FORWARD_SYNTH_SYSTEM = (
    "You are an expert American English linguist and Brazilian Portuguese bilingual editor. "
    "Generate realistic, authentic non-native English sentences written by Brazilian Portuguese "
    "or Romance-language speakers, together with a minimal idiomatic American English edit "
    "and an over-edited rewrite that preserves meaning but unnecessarily changes register, "
    "structure, or wording. Return valid JSON only."
)

REJECTED_OVEREDIT_SYSTEM = (
    "You are generating negative preference examples for a minimal-edit English editor. "
    "Given an English sentence, produce ONE meaning-preserving but unnecessarily rewritten "
    "version according to the requested style/length mode. Do NOT change the factual meaning "
    "or add invented facts. Return ONLY the rewritten sentence, with no explanation or quotes."
)

BACKWARD_CORRUPT_SYSTEM = (
    "You are a linguist simulating realistic Brazilian Portuguese / Romance-language L2 "
    "English errors and calques. Given a clean, natural American English sentence and a "
    "target error category, inject 1 to 2 natural, subtle L2 errors of that category while "
    "keeping the exact same meaning and remaining tokens untouched. Return ONLY the "
    "corrupted sentence, with no explanation or quotes."
)


def build_chat_messages(text: str, zero_shot: bool = False) -> list[dict[str, str]]:
    sys_prompt = ZERO_SHOT_SYSTEM_PROMPT if zero_shot else SYSTEM_PROMPT
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": text},
    ]
